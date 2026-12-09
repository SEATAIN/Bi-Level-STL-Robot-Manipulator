"""Maze manipulation trainer with per-component reward diagnostics.

The collect loop is derived from the frozen manipulation_training.py loop.
Reward accounting preserves the original term arithmetic and float32 order.
Explicit offline safety-offset lessons gradually introduce the original
constraints. Raw safety is recorded independently; complete-task training and
all online acceptance use zero offset. The controller and plant are unchanged.
"""
import hashlib
import json
from pathlib import Path
import zipfile

import jax
import jax.numpy as jnp
import numpy as np

from .. import manipulation_training as base
from ..manipulation_training import (NativeBatch, stack_observations,
    placement_completion_start_step, training_geometry_config, ordered_time_mask,
    grounded_progress, completion_bonus, predicate_names,
    apply_carry_pose_curriculum, placement_transport_radius, placement_transport_target,
    apply_placement_height_curriculum, apply_placement_transport_pose_curriculum,
    apply_placement_release_curriculum, apply_placement_opening_curriculum, PREDICATES)
from .runtime import native_batch_predicates, source_hashes


def training_safety_slack(config, stage):
    """Explicit offline safety curriculum; full-task acceptance stays original.

    Section III-A permits task-specific staged introduction of safety.
    The offset is a curriculum implementation, never a feedback controller.
    Zero preserves the original measured arrays and all online predicates.
    """
    slack = float(stage.get('safety_slack_m', 0.))
    if not np.isfinite(slack) or not 0 <= slack <= .04:
        raise ValueError('Offline safety slack must lie between0 and4cm')
    if slack and (stage['active_events'] == 5 or stage is config['tgpo']['curriculum']['stages'][-1]):
        raise ValueError('Complete-task training and admission require zero safety slack')
    return slack


def apply_training_safety_curriculum(config, stage, values):
    raw_safety = values[...,0].copy()
    slack = training_safety_slack(config, stage)
    if slack:
        values = values.copy()
        values[...,0] += slack / config['task']['distance_scale']
    return values, raw_safety


def opening_stability_deferred(config, stage):
    """Learn the auxiliary aperture goal before native placement stability.

    Only explicitly named offline four-event lessons may defer stable_C.
    Native placement and the complete mission always retain the original G.
    """
    if "defer_placement_stability" not in stage:
        return False
    minimum = stage.get("placement_opening_reference_min_m")
    deadline = next(c["interval"][1] for c in config["task_spec"]["clauses"]
                    if c["op"] == "F" and c.get("predicate") == "placed_" + config["manipulation"]["place"])
    if (stage["defer_placement_stability"] is not True
            or minimum not in (.003, .005, .01, .02, .03)
            or stage.get("active_events") != 4 or stage.get("horizon_seconds") != deadline
            or stage.get("placement_opening_bottom_max_m") != .005
            or stage.get("placement_opening_upright_angle_deg") != 10.
            or stage.get("name") != f"opening_C_reference_{round(minimum * 1000)}mm_before_stability"
            or stage is config["tgpo"]["curriculum"]["stages"][-1]):
        raise ValueError("Stability may be deferred only in named offline aperture-reference lessons")
    return True


FULL_TIME_COURSES = (
    dict(name='full_task_learned_time_neighbourhood', active_events=5,
         horizon_seconds=70., pickup_mode='lift',
         offline_time_bounds_seconds=[[6., 7.], [24., 25.], [36., 38.],
                                      [53., 55.], [59., 70.]]),
    dict(name='full_task_expanded_time_neighbourhood', active_events=5,
         horizon_seconds=70., pickup_mode='lift',
         offline_time_bounds_seconds=[[4., 9.], [20., 26.], [32., 42.],
                                      [50., 58.], [59., 70.]]),
)

E_RADIUS_COURSES = tuple(
    {**json.loads(json.dumps(FULL_TIME_COURSES[0])),
     'name': f'full_task_E_proxy_r{mm}mm', 'target_radii_m': {'E': mm / 1000.}}
    for mm in (140, 120, 100, 80, 60))


def e_radius_training_proxy(stage):
    """Only named offline lessons enlarge E; final/online remain native 4cm."""
    return stage['target_radii_m']['E'] if stage in E_RADIUS_COURSES else None


def update_original_E_score(score, right, step, window):
    """Logging only: native F_E, independent of the training proxy history."""
    active = (np.asarray(step) >= window[0]) & (np.asarray(step) <= window[1])
    return np.maximum(score, np.where(active, right, -np.inf))


def full_time_training_domain(config, stage):
    """Explicit offline supports; E proxy courses are logged separately."""
    courses = FULL_TIME_COURSES + E_RADIUS_COURSES
    names = {s['name'] for s in courses}
    if 'offline_time_bounds_seconds' not in stage:
        if stage.get('name') in names:
            raise ValueError('Named full-task time courses require their explicit bounds')
        return None
    if (stage not in courses
            or stage is config['tgpo']['curriculum']['stages'][-1]):
        raise ValueError('Only exact named nonfinal sampling courses may restrict time support')
    events = [c for c in config['task_spec']['clauses'] if c['op'] != 'G']
    bounds = np.asarray(stage['offline_time_bounds_seconds'], float)
    original = np.asarray([c['interval'] for c in events], float)
    dt = config['control_dt']
    if (bounds.shape != (5, 2) or original.shape != bounds.shape
            or not np.isfinite(bounds).all() or np.any(bounds[:, 0] > bounds[:, 1])
            or np.any(bounds[:, 0] < original[:, 0]) or np.any(bounds[:, 1] > original[:, 1])
            or not np.allclose(bounds / dt, np.rint(bounds / dt), atol=1e-7, rtol=0)
            or np.any(np.maximum.accumulate(bounds[:, 0]) > bounds[:, 1])):
        raise ValueError('Offline full-task times must be ordered on-grid subsets of original event windows')
    return np.rint(bounds / dt).astype(np.int32)


def same_task_time_support_expansion(config, previous_stage, next_stage):
    """Actual full-eight-clause rho elites remain valid when support grows."""
    stages = config['tgpo']['curriculum']['stages']
    if next_stage != previous_stage + 1 or not 0 <= previous_stage < next_stage < len(stages):
        return False
    if any(e_radius_training_proxy(stages[i]) is not None for i in (previous_stage, next_stage)):
        return False  # A changed goal radius makes previous fitness incomparable.
    before = full_time_training_domain(config, stages[previous_stage])
    if before is None:
        return False
    after = full_time_training_domain(config, stages[next_stage])
    if after is None:
        final = dict(name='lesson_011', active_events=5, horizon_seconds=70., pickup_mode='lift')
        if next_stage != len(stages) - 1 or stages[next_stage] != final:
            return False
        after = np.rint(np.asarray([c['interval'] for c in config['task_spec']['clauses']
                                   if c['op'] != 'G']) / config['control_dt']).astype(np.int32)
    return bool(np.all(after[:, 0] <= before[:, 0]) and np.all(after[:, 1] >= before[:, 1]))


class FullTimeCurriculumTGPO(base.ManipulationTGPO):
    """Immutable per-lesson domain; fresh JIT closures prevent stale bounds."""
    def __init__(self, config, model, domain):
        self.full_time_course_domain = jnp.asarray(domain)
        super().__init__(config, model)

    def sampling_domain(self, active_events=None):
        if active_events == 5:
            return self.full_time_course_domain
        return super().sampling_domain(active_events)


WITNESS_FIELD = 'training_event_not_before_seconds_by_active_events'


def prefix_witness_start(config, stage):
    """An explicit offline clock conjunct prevents early enlarged-P credit.

    This is a stricter curriculum task, not a new online predicate. Original
    Until guards still start at mission time zero. The complete five-event
    lesson and every online evaluator use the unchanged original formula.
    """
    mapping = config['tgpo']['curriculum'].get(WITNESS_FIELD, {})
    if any(key not in ('3', '4') or set(events) != {'P'} for key, events in mapping.items()):
        raise ValueError('Only offline three/four-event P lessons may have a clock conjunct')
    clauses = [clause for clause in config['task_spec']['clauses'] if clause['op'] != 'G']
    for events in mapping.values():
        value = events['P']
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value) or not clauses[1]['interval'][1] <= value <= clauses[2]['interval'][1]
                or not np.isclose(value/config['control_dt'], round(value/config['control_dt']))):
            raise ValueError('P clock bound must be on-grid after B deadline and within original P deadline')
    entry = mapping.get(str(stage['active_events']))
    return None if entry is None else float(entry['P'])


def apply_prefix_witness_guard(config, stage, values, times):
    start = prefix_witness_start(config, stage)
    if start is None:
        return values
    result = values.copy()
    column = predicate_names(config).index('P')
    # Dimensionless robustness for clock>=start, using one second per unit.
    # min(P, clock-start) is the quantitative conjunction. Keeping the Until
    # window itself unchanged preserves its left prefix from t=0.
    result[..., column] = np.minimum(result[..., column], np.asarray(times)-start)
    return result


class NativeTrainer(base.ManipulationTrainer):
    def __init__(self, *args, **kwargs):
        config = args[0] if args else kwargs["config"]
        for stage in config["tgpo"]["curriculum"]["stages"]:
            training_safety_slack(config,stage)
            prefix_witness_start(config,stage)
            full_time_training_domain(config,stage)
        super().__init__(*args, **kwargs)
        if self.config.get("id") != "manipulation_common":
            raise ValueError("This trainer requires the maze manipulation task profile")
        self.sources = {p.removeprefix("simulation_franka/"): v for p,v in source_hashes().items()}
        self.training_components = {}
        self.training_diagnostics = {}
        self._time_sampling_signature = None
        self.archive_sources()

    def configure_time_curriculum_sampler(self):
        domain = full_time_training_domain(self.config, self.stage_spec())
        signature = None if domain is None else tuple(map(tuple, domain.tolist()))
        if signature == self._time_sampling_signature:
            return
        # Actor/critic TrainStates, all Adam state, keys, RNG and physics are
        # independent of this sampler object and remain untouched.
        self.planner = (base.ManipulationTGPO(self.config, self.plant.model) if domain is None
                        else FullTimeCurriculumTGPO(self.config, self.plant.model, domain))
        self._time_sampling_signature = signature


    def archive_sources(self):
        fingerprint = hashlib.sha256(json.dumps(self.sources,sort_keys=True).encode()).hexdigest()
        with zipfile.ZipFile(self.output / "checkpoints.zip", "a", zipfile.ZIP_DEFLATED) as archive:
            key = "source_" + fingerprint + "/"
            if key + "manifest.json" not in archive.namelist():
                for name in self.sources:
                    archive.write(Path(__file__).resolve().parents[1] / name, key + name)
                archive.writestr(key + "manifest.json", json.dumps(self.sources,indent=2))
                archive.writestr(key + "resolved_config.json", json.dumps(self.config,indent=2))

    def train_iteration(self):
        original = base.append_training_record
        original_elites = base.rho_ranked_elites
        previous_stage = self.stage
        capture_elites = full_time_training_domain(self.config, self.stage_spec()) is not None
        captured = {}
        def tracked_elites(*args, **kwargs):
            result = original_elites(*args, **kwargs)
            captured['value'] = result
            return result
        def record_with_diagnostics(path, record):
            if (capture_elites and record['promoted']
                    and same_task_time_support_expansion(self.config, previous_stage, self.stage)):
                self.elite_times, self.elite_scores = captured['value']
                self.training_diagnostics['same_full_task_rho_elites_retained_on_time_expansion'] = True
            record.update(update_kind=self.last_update_kind,
                config_sha256=self.fingerprint, reward_revision=base.REWARD_REVISION,
                source_manifest_sha256=hashlib.sha256(json.dumps(self.sources,sort_keys=True).encode()).hexdigest())
            record["safety_training_slack_m"] = self.training_diagnostics["safety_training_slack_m"]
            record["original_safety_pass_rate"] = self.training_diagnostics["original_safety_pass_rate"]
            record["mean_original_minimum_safety_rho"] = self.training_diagnostics["mean_original_minimum_safety_rho"]
            for name, value in self.training_components.items():
                record["reward_" + name] = value["scaled_mean"]
            original(path, record)
            detail = {"iteration": self.iteration, "update_kind": self.last_update_kind,
                "curriculum_stage": record["curriculum_stage"], "curriculum_task": record["curriculum_task"],
                "config_sha256": self.fingerprint, "source_manifest_sha256": record["source_manifest_sha256"],
                "reward_revision": base.REWARD_REVISION, "reward_coefficients": self.config["tgpo"]["reward"],
                "training_diagnostics": self.training_diagnostics,
                "deployed_validation": self.last_deployed_validation if record["deterministic_validation_success_rate"] is not None else None}
            with (self.output / "diagnostics.jsonl").open("a") as stream:
                stream.write(json.dumps(detail,allow_nan=False) + "\n")
        base.append_training_record = record_with_diagnostics
        if capture_elites:
            base.rho_ranked_elites = tracked_elites
        try:
            return super().train_iteration()
        finally:
            base.append_training_record = original
            if capture_elites:
                base.rho_ranked_elites = original_elites

    def restore(self):
        """Resume the current training run."""
        return super().restore()

    def validate_deployed(self):
        rate = super().validate_deployed()
        formula_only = not self.config['tgpo']['curriculum'].get('require_grounded_progress', False)
        acceptance = 'stage_STL_formula' if formula_only else 'formula_and_selected_time'
        self.last_deployed_validation['acceptance'] = acceptance
        for batch in self.last_deployed_validation['batches']:
            diagnostic = batch['diagnostics']
            diagnostic['validation_acceptance'] = acceptance
            diagnostic['validation_goal_scope'] = ('offline_E_radius_proxy'
                if e_radius_training_proxy(self.stage_spec()) is not None else 'native4cm_full_task')
            diagnostic['selected_time_is_diagnostic_only'] = formula_only
            if formula_only:
                diagnostic.setdefault('offline_prefix_formula_pass_rate', batch['success_rate'])
                diagnostic.setdefault('selected_time_pose_certificate_pass_rate',
                                      diagnostic['time_grounded_completion_rate'])
                diagnostic['validation_requires_pose_certificate'] = False
        return rate

    def _active_scores(self, history, horizon):
        if not opening_stability_deferred(self.config, self.stage_spec()):
            return super()._active_scores(history, horizon)
        events = set(self.planner.formula.event_indices[:4])
        indices = [i for i, op in enumerate(self.planner.formula.ops)
                   if (self.planner.formula.windows[i, 0] <= horizon if op == "G"
                       else i in events and self.planner.formula.windows[i, 1] <= horizon)
                   and not (op == "G" and self.planner.formula.clauses[i].get("predicate")
                            == "stable_" + self.config["manipulation"]["place"])]
        return history.scores[..., indices]

    def measured_values(self, observations, obs, *, geometry=True):
        values = native_batch_predicates(self.config, observations)
        if geometry:
            safety = np.asarray(self.measured_geometry(obs))[..., 0]
            values[:, 0] = np.minimum(values[:, 0], safety)
        stage = self.stage_spec()
        self.current_original_E_right = (np.minimum(values[:, 10], values[:, 11]).copy()
            if e_radius_training_proxy(stage) is not None else None)
        if stage.get("pickup_mode") == "approach":
            delta = obs["tcp"] - obs["object_position"]
            reach = (stage["approach_radius_m"] - np.linalg.norm(delta, axis=-1)) / self.config["task"]["distance_scale"]
            down = (-obs["tcp_rotation"][..., 2, 2] - np.cos(np.deg2rad(15))) / (1 - np.cos(np.deg2rad(15)))
            opened = (np.min(obs["fingers"], axis=-1) - .032) / .008
            values[:, 2] = np.minimum(np.minimum(reach, down), opened)
        elif stage.get("pickup_mode") == "grasp":
            values[:, 2] = values[:, 3]  # native bilateral sustained-contact evidence
        elif "lift_bottom_min_m" in stage:
            minimum = stage["lift_bottom_min_m"]
            if not 0 < minimum <= self.config["manipulation"]["lift_object_bottom_min_m"]:
                raise ValueError("Offline lift curriculum must end at the original physical requirement")
            half = np.asarray(self.config["manipulation"]["object"]["size"]) / 2
            bottom = obs["object_position"][..., 2] - np.abs(obs["object_rotation"][..., 2, :]) @ half
            values[:, 2] = np.minimum(values[:, 3], (bottom - minimum) / self.config["task"]["distance_scale"])
        # Offline goal-radius lessons preserve native held evidence, all
        # obstacles, Until guards, and the original final 4 cm acceptance.
        for name, radius in stage.get("target_radii_m", {}).items():
            if name not in (*self.config["manipulation"]["checkpoints"], self.config["manipulation"]["finish"]) or not self.config["target_radius"] <= radius <= .5:
                raise ValueError("Only enlarged offline carry/finish regions are supported")
            target = self.config["target_names"].index(name)
            column = predicate_names(self.config).index("at_E" if name == "E" else name)
            position = obs["tcp"] if name == "E" else obs["object_position"]
            values[:, column] = (radius - np.linalg.norm(position - np.asarray(self.config["target_centers"][target]), axis=-1)) / self.config["task"]["distance_scale"]
        values = apply_carry_pose_curriculum(self.config, stage, values, obs)
        radius = placement_transport_radius(self.config, stage)
        if radius is not None:
            # These records explicitly describe a held-near-D curriculum,
            # never physical release or original-formula placement success.
            target = placement_transport_target(self.config, stage)
            near = (radius - np.linalg.norm(obs["object_position"] - target, axis=-1)) / self.config["task"]["distance_scale"]
            values[:, 8] = np.minimum(values[:, PREDICATES.index("held")], near)
            if stage.get("require_placement_support", False):
                values[:, 8] = np.minimum(values[:, 8],
                    np.where(obs["supported"], 1., -1.))
        values = apply_placement_height_curriculum(self.config, self.stage_spec(), values, obs)
        values = apply_placement_transport_pose_curriculum(self.config, stage, values, observations)
        values = apply_placement_release_curriculum(self.config, self.stage_spec(), values, observations)
        values = apply_placement_opening_curriculum(self.config, stage, values, obs)
        values = apply_prefix_witness_guard(self.config, stage, values,
                                            [o['time'] for o in observations])
        values, self.current_original_safety = apply_training_safety_curriculum(self.config,stage,values)
        return values

    def episode_accounting(self, stacked, components, returns, rho, times,
                           minimum_safety, observations, history):
        """Read-only case accounting from the collected batch, before PPO.

        First-C evidence is the next policy-input float32 snapshot, not an
        independent physics replay. Finger forces in that input are clipped
        at 5 N. Terminal fields retain the native observation precision.
        This logger consumes no random keys and changes no rollout state.
        """
        count = len(observations)
        events = len(self.planner.formula.event_indices)
        features = stacked["features"]
        # Layout is defined by ManipulationPlanner._features. Fail explicitly
        # if a future feature extension would invalidate the decoded fields.
        if events != 5 or features.shape[-1] != 108:
            raise ValueError("Update maze manipulation episode logging for the new feature layout")
        flags = np.asarray(features[..., -events:])
        seen = np.any(flags[..., 3] > .5, axis=0)
        first = np.argmax(flags[..., 3] > .5, axis=0)
        snapshots = np.asarray(features[first, np.arange(count)])
        grounded = np.asarray(history.grounded)
        scores = np.asarray(history.scores)
        seconds = np.asarray(times) * self.config["control_dt"]
        native_terminal = native_batch_predicates(self.config, observations)
        labels = ("distance", "invariance", "progress", "success", "terminal_robustness")
        result = []
        for i, observation in enumerate(observations):
            certificate = None
            if seen[i]:
                f = snapshots[i]
                certificate = dict(
                    source="next_policy_input_float32; finger_forces_clipped_at_5N",
                    time_seconds=float(first[i] * self.config["tgpo"]["policy_dt"]),
                    opening_reference_m=float(f[31] * .04),
                    actual_fingers_m=(f[29:31] * .04).tolist(),
                    finger_forces_N=(f[64:66] * 5).tolist(),
                    held=bool(f[62] > .5), supported=bool(f[63] > .5),
                    object_position_m=f[44:47].tolist(),
                    object_tilt_deg=float(np.rad2deg(np.arccos(np.clip(f[55], -1, 1)))))
            elif grounded[i, 3]:
                certificate = dict(source="native_terminal_observation",
                    time_seconds=float(observation["time"]),
                    opening_reference_m=float(observation["opening_reference"]),
                    actual_fingers_m=np.asarray(observation["fingers"]).tolist(),
                    finger_forces_N=np.asarray(observation["finger_forces"]).tolist(),
                    held=bool(observation["held"]), supported=bool(observation["supported"]),
                    object_position_m=np.asarray(observation["object_position"]).tolist(),
                    object_tilt_deg=float(np.rad2deg(np.arccos(np.clip(
                        observation["object_rotation"][2, 2], -1, 1)))))
            result.append(dict(case_index=i, return_scaled=float(returns[i]),
                reward_components_scaled={name: float(v[i] * self.config["tgpo"]["reward"]["scale"])
                                          for name, v in zip(labels, components)},
                active_prefix_rho=float(rho[i]), original_minimum_safety_rho=float(minimum_safety[i]),
                clause_scores=[float(v) if np.isfinite(v) else None for v in scores[i]],
                grounded_events=grounded[i].astype(bool).tolist(),
                allocation_seconds=seconds[i].tolist(),
                terminal_opening_reference_m=float(observation["opening_reference"]),
                terminal_actual_fingers_m=np.asarray(observation["fingers"]).tolist(),
                terminal_finger_forces_N=np.asarray(observation["finger_forces"]).tolist(),
                terminal_held=bool(observation["held"]), terminal_supported=bool(observation["supported"]),
                terminal_object_position_m=np.asarray(observation["object_position"]).tolist(),
                terminal_original_placed_C_rho=float(native_terminal[i, 8]),
                first_C_certificate_snapshot=certificate))
        return dict(collection_actor_latent_std=np.exp(np.clip(np.asarray(
                        self.actor.params["params"]["log_std"]), -5, 1)).tolist(),
                    episode_accounting=result)

    def collect(self, deterministic=False, select_times=False):
        self.configure_time_curriculum_sampler()
        p, cfg = self.planner, self.config["tgpo"]
        stage = self.stage_spec()
        scale = float(stage.get("obstacle_scale_xy", 1.))
        height_scale = float(stage.get("obstacle_scale_z", 1.))
        if (scale, height_scale) != (self.training_obstacle_scale_xy, self.training_obstacle_scale_z):
            from .runtime import ManipulationPrediction
            geometry = training_geometry_config(self.config, stage)
            replacement = NativeBatch(geometry, self.batch_size, threads=cfg.get("rollout_threads", 8))
            self.plant.close()
            self.plant = replacement
            self.measured_geometry = jax.jit(ManipulationPrediction(geometry).predicates)
            self.training_obstacle_scale_xy = scale
            self.training_obstacle_scale_z = height_scale
        seconds = stage["horizon_seconds"]
        horizon = round(seconds / self.config["control_dt"])
        active_events = stage["active_events"]
        defer_stability = opening_stability_deferred(self.config, stage)
        success_start_step = 0 if defer_stability else placement_completion_start_step(self.config, stage)
        substeps = round(cfg["policy_dt"] / self.config["control_dt"])
        observations = self.plant.reset(self.rng)
        obs = stack_observations(observations)
        values = self.measured_values(observations, obs, geometry=False)
        proxy_radius = e_radius_training_proxy(stage)
        original_E_score = None
        if proxy_radius is not None:
            original_E_window = p.formula.windows[-1]
            original_E_score = update_original_E_score(
                np.full(self.batch_size, -np.inf), self.current_original_E_right,
                np.rint(np.asarray([o['time'] for o in observations]) / self.config['control_dt']),
                original_E_window)
        minimum_original_safety = self.current_original_safety.copy()
        hist = p.advance(p.formula.empty((self.batch_size,)), values)
        self.key, kt = jax.random.split(self.key)
        if select_times:
            times, acceptance = p.select_times(jax.random.split(kt, self.batch_size), self.critic.params,
                                               obs, hist, self.elite_times, self.elite_scores, active_events=active_events)
        else:
            times, acceptance = p.sample_times(kt, self.critic.params, obs, hist, self.elite_times, self.elite_scores,
                                               active_events=active_events)
        if not np.all(np.asarray(ordered_time_mask(times, active_events))):
            raise RuntimeError("Time allocation violates the active subgoal order")
        transitions = []
        components = np.zeros((5, self.batch_size), np.float64)
        minimum_tcp_z = np.full(self.batch_size, np.inf)
        maximum_object_z = np.full(self.batch_size, -np.inf)
        ever_held = np.zeros(self.batch_size, bool)
        for start in range(0, horizon, substeps):
            self.key, ka = jax.random.split(self.key)
            action, data = p.act(self.actor.params, self.critic.params, obs, hist, times, ka, deterministic)
            action = np.asarray(action)
            reward = np.zeros(self.batch_size, np.float32)
            before = grounded_progress(hist, active_events)
            for _ in range(min(substeps, horizon - start)):
                observations = self.plant.step(action, evaluate_geometry=False)
                minimum_tcp_z = np.minimum(minimum_tcp_z, [o["tcp"][2] for o in observations])
                maximum_object_z = np.maximum(maximum_object_z, [o["object_position"][2] for o in observations])
                ever_held |= np.asarray([o["held"] for o in observations])
                obs = stack_observations(observations)
                values = self.measured_values(observations, obs)
                if proxy_radius is not None:
                    original_E_score = update_original_E_score(
                        original_E_score, self.current_original_E_right,
                        np.rint(np.asarray([o['time'] for o in observations]) / self.config['control_dt']),
                        original_E_window)
                minimum_original_safety = np.minimum(minimum_original_safety,self.current_original_safety)
                hist = p.advance(hist, values, times, tolerance=round(cfg["tolerance_seconds"] / self.config["control_dt"]))
                term = cfg["reward"]["distance"] * p.reward_distance(observations, hist, active_events, stage) / substeps
                reward += term
                components[0] += term
                inv = np.zeros(self.batch_size)
                for i, op in enumerate(p.formula.ops):
                    if op == "G" and p.formula.windows[i, 0] <= start and not (stage.get("pickup_mode") == "approach" and i != 0):
                        inv += np.asarray(hist.scores[..., i]) < 0
                    elif op == "U" and p.formula.windows[i, 1] <= horizon:
                        inv += (np.asarray(hist.prefix[..., i]) < 0) & (np.asarray(hist.scores[..., i]) < 0)
                term = cfg["reward"]["invariance"] * inv / substeps
                reward += term
                components[1] += term
            progress = grounded_progress(hist, active_events)
            term = cfg["reward"]["progress"] * (progress - before)
            reward += term
            components[2] += term
            rho = np.min(np.asarray(self._active_scores(hist, horizon)), axis=-1)
            # Stepwise Eq. (4) matches the original car reward: completion
            # continues to earn Rsucc while its safety certificate remains
            # valid. Original-formula success at unrelated times is excluded.
            term = (completion_bonus(hist, rho, active_events, cfg["reward"]["success"])
                    * (np.asarray(hist.step) >= success_start_step))
            reward += term
            components[3] += term
            terminal = start + substeps >= horizon
            if terminal:
                term = cfg["reward"]["terminal_robustness"] * np.clip(rho, -100, 100)
                reward += term
                components[4] += term
            transitions.append({**data, "reward": jnp.asarray(reward * cfg["reward"]["scale"], jnp.float32),
                                "done": jnp.full((self.batch_size,), terminal)})
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *transitions)
        rho = np.min(np.asarray(self._active_scores(hist, horizon)), axis=-1)
        self.collection_diagnostics = {"training_obstacle_scale_xy": self.training_obstacle_scale_xy,
                                       "training_obstacle_scale_z": self.training_obstacle_scale_z,
                                       "deterministic": deterministic, "fraction_ever_held": float(ever_held.mean()),
                                       "time_selection": "critic_argmax_64_per_case" if select_times else "training_mixture",
                                       "mean_minimum_tcp_height_m": float(minimum_tcp_z.mean()),
                                       "mean_maximum_payload_height_m": float(maximum_object_z.mean()),
                                       "maximum_payload_height_m": float(maximum_object_z.max())}
        self.collection_diagnostics.update(
            safety_training_slack_m=training_safety_slack(self.config,stage),
            original_safety_pass_rate=float(np.mean(minimum_original_safety >= 0)),
            mean_original_minimum_safety_rho=float(minimum_original_safety.mean()),
            minimum_original_safety_rho=float(minimum_original_safety.min()),
            success_semantics="Explicit offline proxy" if training_safety_slack(self.config,stage) else "Original safety; stage-specific goal prefix")
        self.collection_diagnostics.update(
            offline_P_witness_not_before_seconds=prefix_witness_start(self.config,stage),
            offline_P_witness_clock_scale_seconds=1. if prefix_witness_start(self.config,stage) is not None else None)
        rotation = np.asarray([o["object_rotation"] for o in observations])
        position = np.asarray([o["object_position"] for o in observations])
        half = np.asarray(self.config["manipulation"]["object"]["size"]) / 2
        tabletop = self.config["table"]["center"][2] + self.config["table"]["half_size"][2]
        self.collection_diagnostics.update(
            mean_terminal_payload_tilt_deg=float(np.rad2deg(np.arccos(np.clip(rotation[:, 2, 2], -1, 1))).mean()),
            mean_terminal_payload_bottom_m=float((position[:, 2] - np.abs(rotation[:, 2, :]) @ half - tabletop).mean()),
            fraction_terminal_supported=float(np.mean([o["supported"] for o in observations])))
        self.collection_diagnostics.update(curriculum_task=stage["name"],
            offline_full_task_time_bounds_seconds=stage.get('offline_time_bounds_seconds'),
            offline_placement_stability_deferred=defer_stability,
            safety_pass_rate=float(np.mean(np.asarray(hist.scores[:, 0]) >= 0)),
            pickup_or_curriculum_pass_rate=float(np.mean(np.asarray(hist.scores[:, 1]) >= 0)),
            time_grounded_completion_rate=float(np.mean(grounded_progress(hist, active_events) == active_events)),
            mean_latent_action=np.asarray(stacked["latent"]).mean((0, 1)).tolist(),
            clause_mean_scores=[float(v) if np.isfinite(v) else None for v in np.asarray(hist.scores).mean(0)])
        progress = grounded_progress(hist, active_events)
        seconds = np.asarray(times) * self.config["control_dt"]
        self.collection_diagnostics.update(
            time_grounded_prefix_pass_rates=[float(np.mean(progress >= k)) for k in range(1, active_events + 1)],
            ordered_active_time_rate=float(np.mean(np.asarray(ordered_time_mask(times, active_events)))),
            allocation_seconds_min=seconds.min(0).tolist(),
            allocation_seconds_mean=seconds.mean(0).tolist(),
            allocation_seconds_max=seconds.max(0).tolist())
        if "placement_opening_reference_min_m" in stage:
            native_terminal = native_batch_predicates(self.config, observations)
            self.collection_diagnostics.update(
                opening_reference_curriculum=True,
                opening_reference_goal_m=float(stage["placement_opening_reference_min_m"]),
                mean_terminal_opening_reference_m=float(np.asarray(obs["opening_reference"]).mean()),
                mean_terminal_actual_min_finger_m=float(np.min(np.asarray(obs["fingers"]), axis=-1).mean()),
                **{f"terminal_original_placed_{self.config['manipulation']['place']}_pass_rate":
                    float(np.mean(native_terminal[:, 8] >= 0))})
        labels = ("distance", "invariance", "progress", "success", "terminal_robustness")
        reconstruction = components.sum(0) * cfg["reward"]["scale"]
        actual = np.asarray(stacked["reward"]).sum(0)
        if not np.allclose(reconstruction, actual, atol=.02, rtol=2e-5):
            raise RuntimeError("Recorded reward components do not reconstruct collected returns")
        detail = {name: {"unscaled_mean": float(v.mean()), "unscaled_std": float(v.std()),
                         "unscaled_min": float(v.min()), "unscaled_max": float(v.max()),
                         "scaled_mean": float(v.mean() * cfg["reward"]["scale"])}
                  for name, v in zip(labels, components)}
        self.collection_diagnostics["reward_components"] = detail
        self.collection_diagnostics.update(self.episode_accounting(
            stacked, components, actual, rho, times, minimum_original_safety, observations, hist))
        if proxy_radius is not None:
            original_full = np.minimum(np.min(np.asarray(hist.scores)[:, :-1], axis=-1), original_E_score)
            if not np.isfinite(original_full).all() or not np.isfinite(original_E_score).all():
                raise RuntimeError('Native E shadow requires the complete original event window')
            self.collection_diagnostics.update(
                success_semantics='Explicit offline E radius proxy; original4cm shadow is logging only',
                offline_E_target_radius_proxy_m=proxy_radius,
                original_E_event_pass_rate=float(np.mean(original_E_score >= 0)),
                original_E_event_mean_rho=float(np.mean(original_E_score)),
                original_full_task_shadow_pass_rate=float(np.mean(original_full >= 0)),
                original_full_task_shadow_mean_rho=float(np.mean(original_full)))
            for case, event, full in zip(self.collection_diagnostics['episode_accounting'], original_E_score, original_full):
                case.update(original_E_event_rho=float(event), original_full_task_rho=float(full),
                            original_full_task_success=bool(full >= 0))
        if not deterministic:
            self.training_components = detail
            self.training_diagnostics = json.loads(json.dumps(self.collection_diagnostics))
        return stacked, rho, times, float(acceptance), observations, hist

