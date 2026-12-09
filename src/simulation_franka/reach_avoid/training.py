"""PPO curriculum training with surrogate rollouts and native MuJoCo validation."""
import csv
import copy
import hashlib
import json
from pathlib import Path
import zipfile

from flax import serialization
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from ..manipulation_training import ManipulationTrainer, rho_ranked_elites, balanced_minibatches
from ..tgpo import generalized_advantage
from .control import TGPO, Prediction
from .scene import MotionScene, NativeBatch, stack, measured


def atomic(path, data):
    path=Path(path);temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def sources():
    root=Path(__file__).resolve().parents[1]
    files=[*root.glob('*.py'),*root.glob('*.c'),*Path(__file__).parent.glob('*.py'),
        root/'manipulation_common/temporal.py',root/'maze_pick_place/temporal.py']
    return {str(p.relative_to(root.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def progress(history,active):
    return jnp.sum(jnp.cumprod(history.grounded[...,:active].astype(jnp.int32),axis=-1),axis=-1)


class Trainer(ManipulationTrainer):
    def __init__(self,config,output,seed=1007):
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
        self.backend='surrogate';self.pending_MC=4;self.native_updates=0;self.ready=False
        self.plant=None;self.history=[];self.initialization={'kind':'fresh_ordinary_Gaussian_PPO','seed':seed}
        self.update=jax.jit(self._update);self.critic_update=jax.jit(self._critic_update)
        self.surrogate_rollout=jax.jit(self._surrogate_rollout,static_argnames=('active','horizon','deterministic'))
        self.fingerprint=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
        self.source_hashes=sources()
        self._training_geometry_stage=None

    def configure_training_geometry(self):
        """Configure training geometry."""
        height=self.stage_spec().get('training_obstacle_height_m',.2)
        if self.backend=='native':
            assert height==.2
        key=(self.stage,self.backend)
        if self._training_geometry_stage==key:return
        resolved=copy.deepcopy(self.config)
        for obstacle in resolved['obstacles'][1:3]:
            obstacle['center'][2]=height/2
            obstacle['half_size'][2]=height/2
        self.predictor=Prediction(resolved,MotionScene(resolved).model)
        self.values=jax.jit(self.predictor.predicates)
        self.surrogate_rollout=jax.jit(self._surrogate_rollout,static_argnames=('active','horizon','deterministic'))
        self._training_geometry_stage=key

    def initial_predicted(self,key):
        c=self.config
        q=jnp.asarray(c['home'])+jax.random.uniform(key,(self.batch_size,7),minval=-c['tgpo']['initial_jitter_rad'],maxval=c['tgpo']['initial_jitter_rad'])
        offset=self.predictor.gravity_offset(q)
        return dict(q=q,dq=jnp.zeros_like(q),reference=jnp.clip(q+offset,self.predictor.limits[:,0]+.01,self.predictor.limits[:,1]-.01),
            previous_action=jnp.zeros_like(q),fingers=jnp.full((self.batch_size,2),.04),
            tcp=self.predictor.kinematics.forward(q).tcp_position)

    def stage_spec(self):
        return self.config['tgpo']['curriculum']['stages'][self.stage]

    def course_radii(self):
        return jnp.asarray(self.stage_spec().get('training_goal_radii_m',
            [self.config['target_radius']]*len(self.config['target_names'])),jnp.float32)

    @staticmethod
    def with_task_events(o,active):
        return {**o,'task_events':jnp.full(o['q'].shape[:-1],active,jnp.int32)}

    def course_values(self, values, radii=None):
        # Offline goal-radius curriculum only. Never enlarge safety or the
        # Until-left/outside predicates. Default/original4cm is an identity.
        if radii is None:return values
        shift=(radii-self.config['target_radius'])/self.config['task']['distance_scale']
        return values.at[...,1:6].add(shift)

    @property
    def final_stage(self):
        return len(self.config['tgpo']['curriculum']['stages'])-1

    def reward_terms(self,o,before,after,active,terminal):
        c=self.config['tgpo']['reward'];n=progress(after,active)
        index=jnp.minimum(n,active-1)
        targets=self.planner.targets[index]
        distance=-jnp.linalg.norm(o['tcp']-targets,axis=-1)
        violations=(after.scores[...,0]<0).astype(jnp.float32)
        for i in self.planner.formula.event_indices[:active]:
            if self.planner.formula.ops[i]=='U':violations+=((after.prefix[...,i]<0)&(after.scores[...,i]<0)).astype(jnp.float32)
        rho=jnp.min(after.scores[...,:active+1],axis=-1)
        complete=(n==active)&(rho>=0)
        parts=jnp.stack((c['distance']*distance,c['invariance']*violations,
            c['progress']*(n-progress(before,active)),c['success']*complete,
            c['terminal_robustness']*jnp.where(terminal,jnp.clip(rho,-100,100),0)),axis=-1)*c['scale']
        return parts

    def _surrogate_rollout(self,actor,critic,key,o,h,times,*,active,horizon,deterministic,radii=None):
        o=self.with_task_events(o,active)
        def step(carry,index):
            o,h,key=carry;key,ka=jax.random.split(key)
            action,data=self.planner.act(actor,critic,o,h,times,ka,deterministic)
            after=self.predictor.step(o,action,self.predictor.gravity_offset(o['q']))
            v=self.course_values(self.predictor.predicates(after),radii)
            following=self.planner.advance(h,v,times)
            terminal=index==horizon-1
            parts=self.reward_terms(after,h,following,active,terminal)
            return (after,following,key),{**data,'reward':parts.sum(-1),'done':jnp.full((self.batch_size,),terminal),'reward_parts':parts}
        (o,h,key),data=jax.lax.scan(step,(o,h,key),jnp.arange(horizon))
        return data,o,h,key

    def collect(self,deterministic=False,select_times=False,capture=False):
        self.configure_training_geometry()
        active=self.stage_spec()['active_events'];horizon=round(self.stage_spec()['horizon_seconds']/self.config['control_dt'])
        self.key,ko,kt=jax.random.split(self.key,3)
        if self.backend=='native':
            if self.plant is None:self.plant=NativeBatch(self.config,self.batch_size,self.config['tgpo']['rollout_threads'])
            observations=self.plant.reset(self.rng)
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
        rho=np.asarray(h.scores[...,:active+1]).min(-1)
        diag=dict(backend=self.backend,active_events=active,horizon_s=horizon*self.config['control_dt'],
            training_obstacle_height_m=self.stage_spec().get('training_obstacle_height_m',.2),
            training_goal_radii_m=np.asarray(radii).tolist(),
            rho_mean=float(rho.mean()),success_rate=float(np.mean(rho>=0)),
            selected_time_completion_rate=float(np.mean(np.asarray(progress(h,active))==active)),
            clause_pass_rates=np.mean(np.asarray(h.scores[...,:active+1])>=0,axis=0).tolist(),
            reward_component_means=np.asarray(data['reward_parts']).sum(0).mean(0).tolist(),
            allocations_seconds=np.asarray(times*self.config['control_dt']).tolist())
        arrays={k:np.stack([x[k] for x in captured],axis=1) for k in captured[0]} if captured else None
        return data,rho,times,float(acceptance),diag,arrays

    def native_values(self,observations,o):
        predicted=self.values(o)
        actual=measured(self.config,observations)
        return jnp.asarray(actual).at[:,0].set(jnp.minimum(predicted[:,0],actual[:,0]))

    def _critic_update(self,critic,data):
        def loss(params):return .5*jnp.mean((self.planner.critic.apply(params,data['features'])-data['target'])**2)
        value,grad=jax.value_and_grad(loss)(critic.params)
        return critic.apply_gradients(grads=grad),value

    def train_iteration(self):
        is_mc=self.pending_MC>0;self.ready=False
        data,rho,times,acceptance,diag,_=self.collect()
        rewards=data['reward'];values=data['value']
        advantages,targets=generalized_advantage(rewards,values,jnp.zeros_like(values[0]),data['done'],
            self.config['tgpo']['gamma'],1. if is_mc else self.config['tgpo']['gae_lambda'])
        advantages=(advantages-advantages.mean())/(advantages.std()+1e-8)
        batch={k:v.reshape((-1,)+v.shape[2:]) for k,v in data.items() if k not in ('done','reward','reward_parts')}
        batch.update(advantage=advantages.reshape(-1),target=targets.reshape(-1))
        size=len(batch['target']);losses=[]
        for _ in range(self.config['tgpo']['ppo_epochs']):
            self.key,k=jax.random.split(self.key)
            indices=np.asarray(jax.random.permutation(k,size))
            for ids in balanced_minibatches(indices,self.config['tgpo']['minibatch_size']):
                mini=jax.tree.map(lambda x:x[ids],batch)
                if is_mc:
                    self.critic,l=self.critic_update(self.critic,mini);losses.append([np.nan,float(l)])
                else:
                    self.actor,self.critic,l=self.update(self.actor,self.critic,mini);losses.append(np.asarray(l))
        if is_mc:self.pending_MC-=1
        else:
            self.stage_iterations+=1
            if self.backend=='native':self.native_updates+=1
        self.iteration+=1
        self.elite_times,self.elite_scores=rho_ranked_elites(self.elite_times,self.elite_scores,times,jnp.asarray(rho))
        loss=np.asarray(losses)
        record=dict(iteration=self.iteration,stage=self.stage,task=self.stage_spec()['name'],backend=self.backend,
            stage_PPO=self.stage_iterations,native_full_PPO=self.native_updates,update_kind='critic_MC' if is_mc else 'PPO',
            success_rate=float(np.mean(rho>=0)),mean_rho=float(rho.mean()),episode_return=float(rewards.sum(0).mean()),
            actor_loss=None if is_mc else float(loss[:,0].mean()),critic_loss=float(loss[:,1].mean()),
            MH_acceptance=acceptance,config_sha256=self.fingerprint,
            actor_std=np.exp(np.asarray(self.actor.params['params']['log_std'])).tolist(),reward_component_means=diag['reward_component_means'])
        validation=None;promoted=False
        minimum=(self.config['tgpo']['curriculum']['full_task_minimum_iterations'] if self.backend=='native'
            else self.stage_spec().get('minimum_updates',self.config['training_backend']['pretraining_curriculum_minimum_updates']))
        every=self.stage_spec().get('evaluate_every',self.config['tgpo']['curriculum']['evaluate_every'])
        if not is_mc and self.stage_iterations>=minimum and self.stage_iterations%every==0:
            checks=[self.collect(deterministic=True,select_times=True)[4] for _ in range(2)]
            validation=dict(iteration=self.iteration,backend=self.backend,stage=self.stage,batches=checks,
                rates=[x['success_rate'] for x in checks])
            if min(validation['rates']+[x['selected_time_completion_rate'] for x in checks])>=self.config['tgpo']['curriculum']['promotion_success_rate']:
                if self.stage<self.final_stage:self.stage+=1;promoted=True
                elif self.backend=='surrogate':self.backend='native';promoted=True
                else:self.ready=True
                if promoted:
                    self.stage_iterations=0;self.pending_MC=4
                    self.elite_times=jnp.zeros_like(self.elite_times);self.elite_scores=jnp.full_like(self.elite_scores,-jnp.inf)
        record.update(promoted=promoted,ready=self.ready,validation_rates=None if validation is None else validation['rates'])
        self.history.append(record);self.save(record)
        with (self.output/'diagnostics.jsonl').open('a') as f:f.write(json.dumps(dict(record=record,collection=diag,validation=validation))+'\n')
        path=self.output/'metrics.csv';exists=path.exists()
        with path.open('a',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(record));
            if not exists:writer.writeheader()
            writer.writerow(record)
        if promoted or self.ready:
            with zipfile.ZipFile(self.output/'checkpoints.zip','a',zipfile.ZIP_DEFLATED) as z:
                prefix=f"update{self.iteration}_{record['backend']}_stage{record['stage']}/"
                for n in ('checkpoint.msgpack','report.json'):z.write(self.output/n,prefix+n)
        return record

    def save(self,record):
        payload=dict(actor=serialization.to_state_dict(self.actor),critic=serialization.to_state_dict(self.critic),
            key=np.asarray(self.key),rng=json.dumps(self.rng.bit_generator.state),iteration=self.iteration,stage=self.stage,
            stage_iterations=self.stage_iterations,backend=self.backend,pending_MC=self.pending_MC,native_updates=self.native_updates,
            ready=self.ready,elite_times=np.asarray(self.elite_times),elite_scores=np.asarray(self.elite_scores),
            config_json=json.dumps(self.config,sort_keys=True),fingerprint=self.fingerprint,source_sha256=self.source_hashes,
            initialization=self.initialization)
        path=self.output/'.checkpoint.tmp';path.write_bytes(serialization.msgpack_serialize(payload));path.replace(self.output/'checkpoint.msgpack')
        atomic(self.output/'report.json',dict(status='ready_for_evaluation' if self.ready else 'training',
            current=record,backend=self.backend,stage=self.stage,stage_PPO=self.stage_iterations,pending_MC=self.pending_MC,
            native_full_PPO=self.native_updates,config=self.config,source_sha256=self.source_hashes,
            initialization=self.initialization,scope='Training only; surrogate episodes never count as native/formal successes'))

    def restore(self):
        p=serialization.msgpack_restore((self.output/'checkpoint.msgpack').read_bytes())
        if p['fingerprint']!=self.fingerprint or p['source_sha256']!=self.source_hashes:
            raise ValueError('Resume requires the same training configuration and source files')
        self.actor=serialization.from_state_dict(self.actor,p['actor']);self.critic=serialization.from_state_dict(self.critic,p['critic'])
        self.key=jnp.asarray(p['key']);self.rng.bit_generator.state=json.loads(p['rng'])
        for key in ('iteration','stage','stage_iterations','backend','pending_MC','native_updates','ready','initialization'):setattr(self,key,p[key])
        self.elite_times=jnp.asarray(p['elite_times']);self.elite_scores=jnp.asarray(p['elite_scores'])
