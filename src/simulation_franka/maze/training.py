"""Random-initialized native PPO for maze tasks."""
import hashlib
import json
from pathlib import Path

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..reach_avoid.training import Trainer as SharedTrainer, sources as training_sources
from .control import TGPO, Prediction, progress
from .scene import MotionScene, NativeBatch, stack, measured


class Trainer(SharedTrainer):
    def __init__(self, config, output, seed=1007):
        self.config=config;self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.batch_size=config['tgpo']['batch_size'];self.model=MotionScene(config).model
        self.planner=TGPO(config,self.model);self.predictor=Prediction(config,self.model)
        self.values=jax.jit(self.predictor.predicates)
        self.rng=np.random.default_rng(seed);self.key=jax.random.PRNGKey(seed)
        c=config['tgpo'];o=self.initial_predicted(self.key);h=self.planner.formula.empty((self.batch_size,))
        features=self.planner.features(o,h,self.planner.uniform(self.key,self.batch_size))
        optimizer=lambda rate:optax.chain(optax.clip_by_global_norm(c['grad_norm_clip']),optax.adam(rate))
        self.key,ka,kc=jax.random.split(self.key,3)
        self.actor=TrainState.create(apply_fn=self.planner.actor.apply,params=self.planner.actor.init(ka,features),tx=optimizer(c['actor_learning_rate']))
        self.critic=TrainState.create(apply_fn=self.planner.critic.apply,params=self.planner.critic.init(kc,features),tx=optimizer(c['learning_rate']))
        self.elite_times=jnp.zeros((c['elite_size'],len(self.planner.domain)),jnp.int32)
        self.elite_scores=jnp.full((c['elite_size'],),-jnp.inf)
        self.iteration=self.stage=self.stage_iterations=0
        self.backend='native';self.pending_MC=4;self.native_updates=0;self.ready=False
        self.plant=None;self.history=[]
        self.initialization={'kind':'fresh_random_initialization','seed':seed}
        self.update=jax.jit(self._update);self.critic_update=jax.jit(self._critic_update)
        self.surrogate_rollout=jax.jit(self._surrogate_rollout,static_argnames=('active','horizon','deterministic'))
        # MPPI tuning does not participate in actor-only PPO collection.
        training_config={k:v for k,v in config.items() if k not in ('ablations','evaluation','bilevel')}
        training_config['bilevel_initial_reference_mode']=config['bilevel']['initial_reference_mode']
        self.fingerprint=hashlib.sha256(json.dumps(training_config,sort_keys=True).encode()).hexdigest();self.source_hashes=training_sources()
        self._training_geometry_stage=None

    def configure_training_geometry(self):
        # Native physical geometry is always the final unchanged34cm maze.
        return

    def course_values(self, values, radii=None):
        if radii is not None:
            assert np.all(np.asarray(radii)==np.float32(self.config['target_radius']))
        return values

    def reward_terms(self,o,before,after,active,terminal):
        c=self.config['tgpo']['reward'];n=progress(after);old=progress(before)
        distance=-jnp.linalg.norm(o['tcp']-self.planner.targets[jnp.minimum(n,active-1)],axis=-1)
        violations=(after.scores[...,0]<0).astype(jnp.float32)
        for i in (3,5):violations+=(after.scores[...,i]<0).astype(jnp.float32)
        violations+=((after.prefix[...,1]<0)&(after.scores[...,1]<0)).astype(jnp.float32)
        rho=jnp.min(after.scores,axis=-1);complete=(n==active)&(rho>=0)
        return jnp.stack((c['distance']*distance,c['invariance']*violations,c['progress']*(n-old),
            c['success']*complete,c['terminal_robustness']*jnp.where(terminal,jnp.clip(rho,-100,100),0)),axis=-1)*c['scale']

    def collect(self,deterministic=False,select_times=False,capture=False):
        self.configure_training_geometry()
        active=self.stage_spec()['active_events'];horizon=round(self.stage_spec()['horizon_seconds']/self.config['control_dt'])
        self.key,ko,kt=jax.random.split(self.key,3)
        if self.backend=='native':
            if self.plant is None:self.plant=NativeBatch(self.config,self.batch_size,self.config['tgpo']['rollout_threads'])
            initial_population_seed=int(self.rng.integers(2**30))
            initial_cases=cases(self.config,self.batch_size,initial_population_seed)
            observations=self.plant.reset(cases=[x['q'] for x in initial_cases])
            o=stack(observations);v=self.native_values(observations,o)
        else:o=self.initial_predicted(ko);v=self.values(o)
        o=self.with_task_events(o,active)
        radii=self.course_radii()
        if self.backend=='native':
            assert np.all(np.asarray(radii)==np.float32(self.config['target_radius'])),'Native admission always original targets'
        v=self.course_values(v,radii)
        h=self.planner.advance(self.planner.formula.empty((self.batch_size,)),v)
        if select_times:
            times,acceptance=self.planner.select_times(jax.random.split(kt,self.batch_size),self.critic.params,o,h,self.elite_times,self.elite_scores,active_events=active)
        else:times,acceptance=self.planner.sample_times(kt,self.critic.params,o,h,self.elite_times,self.elite_scores,active_events=active)
        captured=[]
        if self.backend=='surrogate':
            data,o,h,self.key=self.surrogate_rollout(self.actor.params,self.critic.params,self.key,o,h,times,active=active,horizon=horizon,deterministic=deterministic,radii=radii)
        else:
            transitions=[]
            if capture:captured.append(dict(predicates=np.asarray(v),qpos=np.asarray([x['qpos'] for x in observations]),tcp=np.asarray([x['tcp'] for x in observations])))
            for index in range(horizon):
                self.key,ka=jax.random.split(self.key)
                action,step_data=self.planner.act(self.actor.params,self.critic.params,o,h,times,ka,deterministic)
                observations=self.plant.step(np.asarray(action),geometry=False)
                after=self.with_task_events(stack(observations),active);v=self.course_values(self.native_values(observations,after),radii)
                following=self.planner.advance(h,v,times)
                terminal=index==horizon-1
                parts=self.reward_terms(after,h,following,active,terminal)
                transitions.append({**step_data,'reward':parts.sum(-1),'done':jnp.full((self.batch_size,),terminal),'reward_parts':parts})
                o,h=after,following
                if capture:captured.append(dict(predicates=np.asarray(v),qpos=np.asarray([x['qpos'] for x in observations]),tcp=np.asarray([x['tcp'] for x in observations])))
            data=jax.tree.map(lambda *a:jnp.stack(a),*transitions)
        jax.block_until_ready(data)
        rho=np.asarray(h.scores).min(-1)
        diag=dict(backend=self.backend,active_events=active,horizon_s=horizon*self.config['control_dt'],
            initial_population_seed=initial_population_seed if self.backend=='native' else None,
            initial_population_proposals=initial_cases[-1]['initial_proposal_index'] if self.backend=='native' else None,
            wall_height_m=max(2*x['half_size'][2] for x in self.config['obstacles']),
            training_goal_radii_m=np.asarray(radii).tolist(),
            rho_mean=float(rho.mean()),success_rate=float(np.mean(rho>=0)),
            selected_time_completion_rate=float(np.mean(np.asarray(progress(h))==active)),
            clause_pass_rates=np.mean(np.asarray(h.scores)>=0,axis=0).tolist(),
            reward_component_means=np.asarray(data['reward_parts']).sum(0).mean(0).tolist(),
            allocations_seconds=np.asarray(times*self.config['control_dt']).tolist())
        arrays={k:np.stack([x[k] for x in captured],axis=1) for k in captured[0]} if captured else None
        return data,rho,times,float(acceptance),diag,arrays

    def native_values(self, observations, o):
        actual=measured(self.config,observations);predicted=self.values(o)
        return jnp.asarray(actual).at[:,0].set(jnp.minimum(predicted[:,0],actual[:,0]))


