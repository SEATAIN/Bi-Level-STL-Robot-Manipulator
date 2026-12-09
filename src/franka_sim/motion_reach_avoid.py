"""Manipulation episodes with parameter loading and optional visualization.
"""
import copy, json
from functools import lru_cache
import jax
import jax.numpy as jnp
import numpy as np
def execution(): return {"backend":jax.default_backend()}
def hardware(): return {}
from simulation_franka.reach_avoid.control import MPPI
from simulation_franka.reach_avoid.scene import MotionScene,NativeBatch,stack,measured

def components(config_json):
    c=json.loads(config_json);model=MotionScene(c).model;control=MPPI(c,model)
    actor=jax.jit(lambda params,o,h,t:control.planner.speed*jnp.tanh(control.planner.actor.apply(params,control.planner._features(o,h,t))[0]))
    return control,actor,jax.jit(control.predictor.predicates)

def episode(config, weights, case, method, steps=None, observer=None):
    resolved=copy.deepcopy(config)
    if method=='low_only':
        baseline=config.get('ablations',{}).get('low_only',{})
        resolved['bilevel'].update(baseline.get('bilevel_overrides',{}))
    control,actor_action,predicates=components(json.dumps(resolved,sort_keys=True));p=control.planner
    env=NativeBatch(config,1,1);observations=env.reset(cases=[case['q']]);o=jax.tree.map(lambda a:a[0],stack(observations))
    native=measured(config,observations)[0];v=jnp.asarray(native).at[0].set(jnp.minimum(predicates(o)[0],native[0]))
    initial_values=v;h=p.advance(p.formula.empty(),v)
    actor=critic=None
    if method!='low_only': actor,critic=jax.device_put((weights['actor']['params'],weights['critic']['params']))
    if method=='low_only':times=jnp.asarray(p.formula.event_domain[:,1],jnp.int32)
    else:
        selected,_=p.select_times(jax.random.PRNGKey(case['selection_seed'])[None],critic,
            jax.tree.map(lambda a:a[None],o),jax.tree.map(lambda a:a[None],h),
            jnp.asarray(weights['elite_times']),jnp.asarray(weights['elite_scores']))
        times=selected[0]
    jax.block_until_ready(times)
    flags=control.advance_flags(control.empty_flags(),v,h.step,times,True)
    key=jax.random.PRNGKey(case['control_seed']);nominal=jnp.zeros((control.h,7),jnp.float32)
    offset=jnp.asarray(env.envs[0].data.qfrc_bias[:7]/env.model.actuator_gainprm[:7,0],jnp.float32)
    if method=='high_only':jax.block_until_ready(actor_action(actor,o,h,times))
    else:
        candidate=control.reference(actor,o,h,times,offset) if method=='full' else nominal
        jax.block_until_ready(control.solve(o,h,flags,times,initial_values,offset,candidate,key))
    jax.block_until_ready(p.advance(h,v,times))
    trace=dict(predicates=[np.asarray(v)],qpos=[observations[0]['qpos']],qvel=[observations[0]['qvel']],
        tcp=[observations[0]['tcp']],actions=[])
    first_contact=None
    limit=p.formula.horizon if steps is None else steps
    if not 0<limit<=p.formula.horizon: raise ValueError("Invalid prefix length")
    if observer: observer(env.envs[0].model,env.envs[0].data,0)
    for index in range(limit):
        if method=='high_only':command=jax.block_until_ready(actor_action(actor,o,h,times))
        else:
            offset=jnp.asarray(env.envs[0].data.qfrc_bias[:7]/env.model.actuator_gainprm[:7,0],jnp.float32)
            if method=='full':nominal=control.reference(actor,o,h,times,offset)
            command,nominal,key=jax.block_until_ready(control.solve(o,h,flags,times,initial_values,offset,nominal,key))
        command=np.asarray(command)
        observations=env.step(command[None],geometry=False)
        o=jax.tree.map(lambda a:a[0],stack(observations))
        actual=measured(config,observations)[0]
        v=jnp.asarray(actual).at[0].set(jnp.minimum(predicates(o)[0],actual[0]))
        h=p.advance(h,v,times);flags=control.advance_flags(flags,v,h.step,times,True)
        jax.block_until_ready((h,flags,v))
        if first_contact is None and observations[0]['contacts']:first_contact=dict(time_s=(index+1)*config['control_dt'],contacts=observations[0]['contacts'])
        for name in ('qpos','qvel','tcp'):trace[name].append(observations[0][name])
        trace['predicates'].append(np.asarray(v));trace['actions'].append(command)
        if observer: observer(env.envs[0].model,env.envs[0].data,index+1)
    arrays={k:np.asarray(v) for k,v in trace.items()}
    complete=limit==p.formula.horizon
    result=p.formula.offline(arrays['predicates']) if complete else dict(success=False,rho=None,clause_rho=None)
    if complete: np.testing.assert_allclose(np.asarray(h.scores),result['clause_rho'],atol=1e-5,rtol=0)
    record=dict(trial=case['trial'],method=method,**result,allocation_seconds=np.asarray(times*config['control_dt']).tolist(),
        simulated_seconds=limit*config['control_dt'],full_original_horizon=complete,execution=execution(),
        first_forbidden_contact=first_contact)
    record['resolved_MPPI']=resolved['bilevel'] if method!='high_only' else None
    record['time_allocation_source']='fixed_original_upper_bounds' if method=='low_only' else 'Uniform_MH_actual_rho_Elite_Critic'
    return record,arrays
