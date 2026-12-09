"""Manipulation episodes with parameter loading and optional visualization.
"""
import json
from functools import lru_cache
import jax
import jax.numpy as jnp
import numpy as np
def execution(): return {"backend":jax.default_backend()}
def hardware(): return {}
from simulation_franka import manipulation_study as study

def episode(config, weights, case, method="full", steps=None, observer=None):
    model, controller, advance = study._episode_components(json.dumps(config, sort_keys=True), study.ManipulationMPPI)
    env = study.NativeSerialPlant(config, model)
    planner, formula = controller.planner, controller.formula
    if method not in ("full", "high_only", "low_only"):
        raise ValueError("Unknown paper ablation")
    full_horizon = formula.horizon
    steps = full_horizon if steps is None else steps
    if not 0 < steps <= full_horizon:
        raise ValueError("Invalid simulation horizon")
    # Keep immutable parameters resident; repeated NumPy arguments otherwise
    # copy the actor weights on every low-level reference generation.
    actor = critic = None
    if method != "low_only": actor, critic = jax.device_put((weights["actor"]["params"], weights["critic"]["params"]))
    initial = env.reset(case["q"], case["object_xy_offset"])
    values = jnp.asarray(study.measured_predicates(config, initial))
    initial_values = values  # Eq. 15 is anchored at mission start, not each MPC update.
    state = study.observation(initial)
    history = advance(formula.empty(), values)
    if method == "low_only":
        allocation = jnp.asarray(np.rint(formula.event_domain.mean(1)), jnp.int32)
    else:
        # Exactly the same state, critic and random seed for full/high-only.
        selected, _ = planner.select_times(jax.random.PRNGKey(case["selection_seed"])[None, :], critic,
            jax.tree.map(lambda v: v[None, ...], state), jax.tree.map(lambda v: v[None, ...], history),
            jnp.asarray(weights["elite_times"]), jnp.asarray(weights["elite_scores"]))
        allocation = selected[0]
    flags = controller.advance_flags(controller.empty_flags(), values, history.step, allocation, True)
    key = jax.random.PRNGKey(case["control_seed"])
    nominal = jnp.zeros((controller.h, 8), jnp.float32)
    offset = state["reference"] - state["q"]
    high_action = jnp.zeros(8, jnp.float32)
    actor_action = jax.jit(lambda obs, hist: planner.speed * jnp.tanh(planner.actor.apply(actor, planner.features(obs, hist, allocation))[0]))
    # Compile the policy and controller before advancing the physical state.
    if method == "high_only":
        jax.block_until_ready(actor_action(state, history))
    else:
        warm_nominal = (controller.reference(actor, state, history, allocation, offset) if method == "full" else nominal)
        jax.block_until_ready(controller.solve(state, history, flags, allocation, initial_values, offset, warm_nominal, key))
    jax.block_until_ready(advance(history, values, allocation,
        tolerance=round(config["tgpo"]["tolerance_seconds"] / config["control_dt"])))
    trace = {"predicates": [np.asarray(values)], "qpos": [initial["qpos"]], "qvel": [initial["qvel"]],
             "tcp": [initial["tcp"]], "object_position": [initial["object_position"]],
             "held": [initial["held"]], "finger_forces": [initial["finger_forces"]],
             "actions": []}
    contacts, first_contact = 0, None
    tolerance = round(config["tgpo"]["tolerance_seconds"] / config["control_dt"])
    # Complete the task horizon even after a failure; its history stays failed.
    if observer: observer(env.model,env.data,0)
    for step in range(steps):
        if method == "high_only":
            if step % controller.substeps == 0:
                high_action = actor_action(state, history)
            command = np.asarray(jax.block_until_ready(high_action))
        else:
            offset = jnp.asarray(env.data.qfrc_bias[:7] / env.model.actuator_gainprm[:7, 0], jnp.float32)
            if method == "full":
                nominal = controller.reference(actor, state, history, allocation, offset)
            command, nominal, key = jax.block_until_ready(controller.solve(state, history, flags, allocation, initial_values,
                                                                           offset, nominal, key))
            command = np.asarray(command)
        measured = env.step(command)
        sample = study.measured_predicates(config, measured)
        state = study.observation(measured)
        history = advance(history, jnp.asarray(sample), allocation, tolerance=tolerance)
        flags = controller.advance_flags(flags, sample, history.step, allocation, True)
        jax.block_until_ready((state, history, flags))
        contacts += len(measured["forbidden_contacts"])
        if first_contact is None and measured["forbidden_contacts"]:
            first_contact = {"time": measured["time"], "contact": measured["forbidden_contacts"][0]}
        for field in ("qpos", "qvel", "tcp", "object_position", "held", "finger_forces"):
            trace[field].append(measured[field])
        trace["predicates"].append(sample); trace["actions"].append(command)
        if observer: observer(env.model,env.data,step+1)
    trace = {k: np.asarray(v) for k, v in trace.items()}
    if steps == full_horizon:
        result = formula.offline(trace["predicates"])
        error = float(np.max(np.abs(np.asarray(history.scores) - result["clause_rho"])))
        if error > 1e-5:
            raise RuntimeError(f"Independent original-formula check disagrees: {error}")
        if contacts and result["success"]:
            raise RuntimeError("Native forbidden near contact was lost from the safety predicate")
    else:
        result = {"success": False, "rho": None, "clause_rho": None}
        error = None
    record = {"trial": case["trial"], "method": method, "success": result["success"], "rho": result["rho"],
              "simulated_seconds": steps * config["control_dt"],
              "allocation_seconds": np.asarray(allocation * config["control_dt"]).tolist(),
              "clause_rho": result["clause_rho"], "independent_formula_error": error,
              "forbidden_near_contact_count": contacts, "first_forbidden_contact": first_contact,
              "full_original_horizon": steps == full_horizon,
              "maximum_payload_height_m": float(trace["object_position"][:, 2].max()),
              "minimum_tcp_height_m": float(trace["tcp"][:, 2].min()), "held_samples": int(trace["held"].sum())}
    return record, trace
