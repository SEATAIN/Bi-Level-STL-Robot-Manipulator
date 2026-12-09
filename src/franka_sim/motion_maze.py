"""Manipulation episodes with parameter loading and optional visualization.
"""
import copy, json
from functools import lru_cache
import jax
import jax.numpy as jnp
import numpy as np
def execution(): return {"backend":jax.default_backend()}
def hardware(): return {}
from simulation_franka.maze.control import MPPI
from simulation_franka.maze.scene import MotionScene,NativeBatch,stack,measured

def components(config_json):
    c=json.loads(config_json);control=MPPI(c,MotionScene(c).model)
    actor=jax.jit(lambda params,o,h,t:control.planner.speed*jnp.tanh(control.planner.actor.apply(params,control.planner._features(o,h,t))[0]))
    return control,actor,jax.jit(control.predictor.predicates)

def episode(config, weights, case, method, steps=None, observer=None):
    verbose=False;stop_on_proven_failure=False;hardware_before={}
    resolved=copy.deepcopy(config)
    if method=='low_only':resolved['bilevel'].update(config['ablations']['low_only']['bilevel_overrides'])
    control,actor_action,predicates=components(json.dumps(resolved,sort_keys=True));p=control.planner
    env=NativeBatch(config,1,1);observations=env.reset(cases=[case['q']]);o=jax.tree.map(lambda a:a[0],stack(observations))
    def observed(obs,o):
        actual=measured(config,obs)[0]
        return jnp.asarray(actual).at[0].set(jnp.minimum(predicates(o)[0],actual[0]))
    v=observed(observations,o);initial_values=v;h=p.advance(p.formula.empty(),v)
    actor=critic=None
    if method!='low_only': actor,critic=jax.device_put((weights['actor']['params'],weights['critic']['params']))
    if method=='low_only':
        fixed=config['ablations']['low_only'].get('fixed_allocation_seconds')
        times=(jnp.asarray(p.formula.event_domain[:,1],jnp.int32) if fixed is None
               else jnp.asarray(np.rint(np.asarray(fixed)/config['control_dt']),jnp.int32))
        assert np.all(np.asarray(times)>=np.asarray(p.domain[:,0])) and np.all(np.asarray(times)<=np.asarray(p.domain[:,1]))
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
    # Extra optimization budget for a cold-start baseline. Repeatedly invoke
    # the SAME solver at the SAME measured t=0, without advancing physics,
    # flags or the task clock. There are no actor actions or stored paths.
    initial_batches=(config['ablations']['low_only'].get('initial_optimizer_batches',0) if method=='low_only' else 0)
    if initial_batches:
        def improve(_,carry):
            mean,rng=carry
            action,shifted,rng=control.solve(o,h,flags,times,initial_values,offset,mean,rng)
            return jnp.concatenate((action[None]/p.speed,shifted[:-1]),axis=0),rng
        nominal,key=jax.block_until_ready(jax.jit(lambda n,k:jax.lax.fori_loop(0,initial_batches,improve,(n,k)))(nominal,key))
    trace=dict(predicates=[np.asarray(v)],qpos=[observations[0]['qpos']],qvel=[observations[0]['qvel']],
        tcp=[observations[0]['tcp']],actions=[])
    first_contact=None
    proven_failure=None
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
        o=jax.tree.map(lambda a:a[0],stack(observations));v=observed(observations,o)
        h=p.advance(h,v,times);flags=control.advance_flags(flags,v,h.step,times,True)
        jax.block_until_ready((h,flags,v))
        if first_contact is None and observations[0]['contacts']:first_contact=dict(time_s=(index+1)*config['control_dt'],contacts=observations[0]['contacts'])
        for name in ('qpos','qvel','tcp'):trace[name].append(observations[0][name])
        trace['predicates'].append(np.asarray(v));trace['actions'].append(command)
        if observer: observer(env.envs[0].model,env.envs[0].data,index+1)
        if stop_on_proven_failure:
            scores=np.asarray(h.scores);prefix=np.asarray(h.prefix);step=index+1
            failed=[i for i in (0,3,5) if scores[i]<0]
            failed += [i for i in (1,2,4) if step>=p.formula.windows[i,1] and scores[i]<0]
            if prefix[1]<0 and scores[1]<0:failed.append(1)
            if failed:
                proven_failure=dict(time_s=step*config['control_dt'],irreversible_clauses=sorted(set(failed)))
                break
        if verbose and (index+1)%200==0:print(json.dumps(dict(progress_s=(index+1)*config['control_dt'],method=method,tcp=observations[0]['tcp'].tolist(),scores=np.asarray(h.scores).tolist())),flush=True)
    arrays={k:np.asarray(v) for k,v in trace.items()}
    full_horizon=len(arrays['actions'])==p.formula.horizon
    if full_horizon:
        result=p.formula.offline(arrays['predicates'])
        np.testing.assert_allclose(np.asarray(h.scores),result['clause_rho'],atol=1e-5,rtol=0)
    else:
        assert steps is not None, "Only an explicitly requested prefix may be incomplete"
        result=dict(success=False,rho=None,clause_rho=None,
            measured_prefix_scores=[float(x) if np.isfinite(x) else None for x in np.asarray(h.scores)])
    record=dict(trial=case['trial'],method=method,**result,allocation_seconds=np.asarray(times*config['control_dt']).tolist(),
        simulated_seconds=len(arrays['actions'])*config['control_dt'],full_original_horizon=full_horizon,execution=execution(),
        proven_failure_stop=proven_failure,
        first_forbidden_contact=first_contact,
        initial_optimizer_batches=initial_batches,
        resolved_MPPI=resolved['bilevel'] if method!='high_only' else None,
        hardware_before=hardware_before,hardware_after=hardware(),
        time_allocation_source=('fixed_original_upper_bounds' if config['ablations']['low_only'].get('fixed_allocation_seconds') is None else 'fixed_within_task_windows') if method=='low_only' else 'Uniform_MH_actual_rho_Elite_Critic')
    return record,arrays
