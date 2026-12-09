"""Seven-axis time-conditioned TGPO and the manuscript's soft-cost MPPI."""
import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import ConvexHull

from ..collision import CollisionModel
from ..design import _tool_geometry
from ..tgpo import Actor, Critic
from ..manipulation_training import ManipulationTGPO
from ..manipulation_control import ManipulationMPPI, predicate_initial_slacks
from ..maze_pick_place.temporal import CurrentGoalToleranceFormula
from .scene import names, tcp_clearance


class Prediction:
    def __init__(self, config, model):
        self.config = config
        g = config['collision_geometry']
        self.collision = CollisionModel(model, config['collision_margin'],
            mesh_refinement_pairs=g['convex_face_mesh_pairs'],
            world_refinement_meshes=g['convex_face_world_meshes'],
            convex_face_max_axes=g['convex_face_max_axes'])
        self.kinematics = self.collision.kinematics
        self.limits = jnp.asarray(model.jnt_range[:7], jnp.float32)
        self.body_masses = jnp.asarray(model.body_mass[list(self.kinematics.body_ids)], jnp.float32)
        self.body_com = jnp.asarray(model.body_ipos[list(self.kinematics.body_ids)], jnp.float32)
        self.gains = jnp.asarray(model.actuator_gainprm[:7, 0], jnp.float32)
        self.gravity = jax.jit(jax.vmap(jax.grad(self._potential)))
        points, frames = [], []
        for gid, vertices in _tool_geometry(model):
            import mujoco
            rot = np.empty(9)
            mujoco.mju_quat2Mat(rot, model.geom_quat[gid])
            local = vertices @ rot.reshape(3,3).T + model.geom_pos[gid]
            local = local[ConvexHull(local).vertices]
            points.extend(local)
            frames.extend([self.kinematics.body_ids.index(int(model.geom_bodyid[gid]))] * len(local))
        self.tool_points = jnp.asarray(np.asarray(points), jnp.float32)
        self.tool_frames = np.asarray(frames)

    def _potential(self, q):
        poses = self.kinematics.forward(q)
        com = poses.positions[:-1] + jnp.einsum('bij,bj->bi', poses.rotations[:-1], self.body_com, precision='highest')
        return jnp.sum(9.81 * self.body_masses * com[:, 2])

    def gravity_offset(self, q):
        return self.gravity(q) / self.gains

    def step(self, o, action, offset):
        c, dt = self.config, self.config['control_dt']
        bound = c['joint_acceleration_limit'] * dt
        v = jnp.clip(jnp.clip(action, -c['joint_speed_limit'], c['joint_speed_limit']),
                     o['previous_action']-bound, o['previous_action']+bound)
        ref = jnp.clip(jnp.clip(o['reference'] + dt*v,
                               o['q']-c['reference_error_limit'], o['q']+c['reference_error_limit']),
                        self.limits[:,0]+.01, self.limits[:,1]-.01)
        tau = .1
        alpha = 1-jnp.exp(-dt/tau)
        ramp = 1-tau*alpha/dt
        q = o['q'] + alpha*(o['reference']-offset-o['q']) + ramp*(ref-o['reference'])
        tcp = self.kinematics.forward(q,o['fingers']).tcp_position
        result=dict(q=q,dq=(q-o['q'])/dt,reference=ref,previous_action=v,fingers=o['fingers'],tcp=tcp)
        if 'task_events' in o:result['task_events']=o['task_events']
        return result

    def predicates(self, o):
        c = self.config
        poses = self.kinematics.forward(o['q'],o['fingers'])
        tcp = poses.tcp_position
        goals = (c['target_radius']-jnp.linalg.norm(tcp[...,None,:]-jnp.asarray(c['target_centers']),axis=-1))/c['task']['distance_scale']
        collision = self.collision.clearance(o['q'],o['fingers']).minimum
        points = (poses.positions[...,self.tool_frames,:]
            + jnp.einsum('...vij,vj->...vi',poses.rotations[...,self.tool_frames,:,:],self.tool_points,precision='highest'))
        area, ws = c['operating_area'], c['workspace']
        edge = jnp.minimum(jnp.min(points[...,:2]-jnp.asarray(area['xy_min']),axis=(-2,-1)),
            jnp.min(jnp.asarray(area['xy_max'])-points[...,:2],axis=(-2,-1)))-area['tool_edge_margin']
        safety = jnp.minimum(collision,edge)
        for gap in (tcp[...,2]-c['task']['tcp_height'][0],c['task']['tcp_height'][1]-tcp[...,2],
                    jnp.min(tcp[...,:2]-jnp.asarray(ws['xy_min']),axis=-1),
                    jnp.min(jnp.asarray(ws['xy_max'])-tcp[...,:2],axis=-1),
                    jnp.min(o['q']-self.limits[:,0],axis=-1),jnp.min(self.limits[:,1]-o['q'],axis=-1),
                    tcp_clearance(c,tcp,xp=jnp)):
            safety = jnp.minimum(safety,gap)
        return jnp.concatenate((safety[...,None]/c['task']['distance_scale'],goals,-goals),axis=-1)


class TGPO(ManipulationTGPO):
    """Reuse the checked ordered Uniform/MH/actual-rho Elite samplers."""
    def __init__(self, config, model):
        self.config = config
        self.formula = CurrentGoalToleranceFormula(config['task_spec']['clauses'],config['control_dt'],
            config['task']['horizon'],names(config),config['tgpo']['tolerance_seconds_by_event'])
        self.domain = jnp.asarray(self.formula.event_domain)
        n = len(self.domain)
        self.witness_groups = [[i] for i in range(n)]
        self.independent_times = self.witness_expansion = tuple(range(n))
        self.has_shared_witness = False
        self.offline_placement_domain = None
        self.offline_prefix_domains = {}
        self.actor = Actor(tuple(config['tgpo']['hidden']),config['tgpo']['initial_log_std'])
        self.critic = Critic(tuple(config['tgpo']['hidden']))
        self.limits = jnp.asarray(model.jnt_range[:7],jnp.float32)
        self.targets = jnp.asarray(config['target_centers'],jnp.float32)
        self.speed = jnp.full((7,),config['joint_speed_limit'],jnp.float32)
        self.features = jax.jit(self._features)
        self.advance = jax.jit(self.formula.advance,static_argnames=('tolerance',))
        self.act = jax.jit(self._act)
        self.sample_times = jax.jit(self._sample_times,static_argnames=('active_events',))
        self.select_times = jax.jit(self._select_times,static_argnames=('active_events',))

    def _features(self,o,h,times):
        bounded = lambda x:jnp.nan_to_num(jnp.clip(x,-10,10),nan=-10)/10
        relative = self.targets-o['tcp'][...,None,:]
        features=jnp.concatenate((2*(o['q']-self.limits[:,0])/(self.limits[:,1]-self.limits[:,0])-1,
            o['dq']/self.speed,(o['reference']-o['q'])/self.config['reference_error_limit'],
            o['previous_action']/self.speed,o['tcp'],relative.reshape(relative.shape[:-2]+(-1,)),
            times/self.formula.horizon,h.step[...,None]/self.formula.horizon,
            bounded(h.scores),bounded(h.prefix),h.grounded.astype(jnp.float32)),axis=-1)
        if self.config['tgpo'].get('current_goal_features',False):
            # This derives the current target from the paper's progress state;
            # it supplies no action, IK solution or extra planning algorithm.
            last=jnp.asarray(o.get('task_events',len(self.targets)),jnp.int32)-1
            p=jnp.minimum(jnp.sum(jnp.cumprod(h.grounded.astype(jnp.int32),axis=-1),axis=-1),last)
            features=jnp.concatenate((features,self.targets[p]-o['tcp']),axis=-1)
        return features


class MPPI(ManipulationMPPI):
    """Shared paper penalty/cost; specialize only seven-action dimensions."""
    def __init__(self,config,model):
        self.config=config
        self.planner=TGPO(config,model)
        self.predictor=Prediction(config,model)
        self.formula=self.planner.formula
        self.initial_slacks=jnp.asarray(predicate_initial_slacks(config))
        self.h=config['bilevel']['horizon_steps'];self.k=config['bilevel']['samples']
        self.substeps=round(config['tgpo']['policy_dt']/config['control_dt'])
        assert self.substeps==1
        assert config['bilevel']['reference_fallback']=='none'
        assert all(config['bilevel'].get(k,0)==0 for k in ('noise_correlation','distance_weight','slew_weight'))
        assert not any(config['bilevel'].get(k,False) for k in ('hard_candidate_filter','weighted_mean_replacement'))
        self._event_lookup={i:k for k,i in enumerate(self.formula.event_indices)}
        self.solve=jax.jit(self._solve)
        self.reference=jax.jit(self._reference)
        self.advance_flags=jax.jit(self._advance_flags)

    def _advance_flags(self,flags,values,step,allocation,observed=False):
        return super()._advance_flags(flags,values,step,allocation,observed=False)

    def _reference(self,actor,obs,history,allocation,offset):
        def step(carry,_):
            o,h=carry
            mean,_=self.planner.actor.apply(actor,self.planner._features(o,h,allocation))
            command=self.planner.speed*jnp.tanh(mean)
            after=self.predictor.step(o,command,offset)
            h=self.formula.advance(h,self.predictor.predicates(after),allocation)
            return (after,h),command/self.planner.speed
        _,nominal=jax.lax.scan(step,(obs,history),None,length=self.h)
        return nominal

    def _solve(self,obs,history,flags,allocation,initial_values,offset,nominal,key):
        c=self.config['bilevel']
        def iteration(i,carry):
            mean,key=carry;key,kn=jax.random.split(key)
            temperature=c['temperature']*c['shrink']**i
            std=c['noise_std']*c['shrink']**(i/2)
            epsilon=std*jax.random.normal(kn,(self.k,self.h,7))
            costs=self._cost(obs,history,flags,allocation,initial_values,offset,mean+epsilon,mean,temperature,std**2)
            weights=jax.nn.softmax(-(costs-costs.min())/temperature)
            return mean+jnp.sum(weights[:,None,None]*epsilon,axis=0),key
        chosen,key=jax.lax.fori_loop(0,c['iterations'],iteration,(nominal,key))
        return chosen[0]*self.planner.speed,jnp.concatenate((chosen[1:],jnp.zeros((1,7))),axis=0),key
