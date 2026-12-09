"""Select a frozen task implementation before importing numerical modules."""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = json.loads((ROOT / 'configs/registry.json').read_text())
METHODS = {'11': 'full', '10': 'high_only', '01': 'low_only',
           'full': 'full', 'high_only': 'high_only', 'low_only': 'low_only'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(scene, device='auto'):
    if scene not in REGISTRY:
        raise ValueError('Unknown task: ' + scene)
    previous = os.environ.get('FRANKA_SIM_PROFILE')
    if previous and previous != scene:
        raise RuntimeError('Run each task in a separate Python process')
    os.environ['FRANKA_SIM_PROFILE'] = scene
    if device != 'auto':
        os.environ['JAX_PLATFORMS'] = 'cpu' if device == 'cpu' else 'cuda'
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/stl_robot_manipulator_matplotlib')
    if scene == 'maze_pick_place':
        from simulation_franka.maze_pick_place import runtime
        runtime.install()


def config(scene, path=None):
    if path:
        from simulation_franka.scene import load_config
        result = load_config(path)
    else:
        if sha(ROOT/REGISTRY[scene]['config'])!=REGISTRY[scene]['config_sha256']:
            raise ValueError('Bundled config was changed; copy a custom template instead')
        result = json.loads((ROOT / REGISTRY[scene]['config']).read_text())
    validate_config(scene, result)
    return result


def validate_config(scene, c):
    import math
    if c['control_dt'] <= 0 or c['physics_dt'] <= 0:
        raise ValueError('Positive physical and control steps are required')
    if not math.isclose(c['control_dt'] / c['physics_dt'], round(c['control_dt'] / c['physics_dt'])):
        raise ValueError('control_dt must contain an integer number of physics steps')
    expected = {'reach_avoid': ['A','B','C','D','E'],
                'reach_avoid_pick_place': ['A','B','C','E'],
                'maze': ['A','P','B'], 'maze_pick_place': ['A','B','P','C','E']}[scene]
    if c['target_names'] != expected:
        raise ValueError('This template requires target roles ' + str(expected))
    if len(c['target_centers']) != len(expected):
        raise ValueError('A centre is required for every target role')
    if c['target_radius'] <= 0:
        raise ValueError('target_radius must be positive')
    horizon = c['task']['horizon']
    for clause in c['task_spec']['clauses']:
        a, b = clause['interval']
        if clause['op'] not in ('F','G','U') or not (0 <= a <= b <= horizon):
            raise ValueError('Only bounded F/G/Until clauses within the horizon are supported')
        if any(not math.isclose(t/c['control_dt'], round(t/c['control_dt']), abs_tol=1e-6) for t in (a,b)):
            raise ValueError('STL endpoints must lie on the control grid')
    clauses=c['task_spec']['clauses']
    if scene=='reach_avoid':
        if len(clauses)!=6 or clauses[0].get('op')!='G' or clauses[0].get('predicate')!='S':
            raise ValueError('The motion template requires one safety G and five ordered F/Until events')
        for clause,target in zip(clauses[1:],expected):
            if clause['op']not in ('F','U') or clause.get('right',clause.get('predicate'))!=target:
                raise ValueError('Motion event roles must remain A/B/C/D/E in that order')
    else:
        original=json.loads((ROOT/REGISTRY[scene]['config']).read_text())
        signature=lambda cs:[{k:v for k,v in x.items()if k!='interval'}for x in cs]
        if signature(clauses)!=signature(original['task_spec']['clauses']):
            raise ValueError('This task family requires its template predicate/role structure; extra clauses need a feature adaptation')
    if scene == 'maze':
        original = json.loads((ROOT / REGISTRY[scene]['config']).read_text())
        if c['task_spec'] != original['task_spec'] or c['control_dt'] != original['control_dt']:
            raise ValueError('The maze hold features currently require the template time grid and STL; geometry may be edited')
    # Do not silently change the original robot/obstacle collision model.
    for obstacle in c['obstacles']:
        if len(obstacle['center']) != 3 or len(obstacle['half_size']) != 3 or min(obstacle['half_size']) <= 0:
            raise ValueError('Obstacles require a 3D centre and positive half sizes')


def load_weights(scene, method, path=None):
    if METHODS[method] == 'low_only':
        return None  # The ablation does not need any trained model file.
    from flax.serialization import msgpack_restore
    p = Path(path) if path else ROOT / REGISTRY[scene]['model']
    if not path and sha(p) != REGISTRY[scene]['model_sha256']:
        raise ValueError('Bundled model hash mismatch: ' + str(p))
    state = msgpack_restore(p.read_bytes())
    for name in ('actor','critic','elite_times','elite_scores'):
        if name not in state:
            raise ValueError('Missing inference state: ' + name)
    return state


def new_cases(scene, c, count=20):
    """New initial states for a custom config; never reuse an old home pose."""
    import numpy as np
    rng=np.random.default_rng(c.get('evaluation',{}).get('seed',1007))
    settings=c.get('evaluation',{})
    result=[]
    for i in range(count):
        result.append(dict(trial=i,q=(np.asarray(c['home'])+rng.uniform(
            -settings.get('initial_jitter_rad',0),settings.get('initial_jitter_rad',0),7)).tolist(),
            object_xy_offset=rng.uniform(-settings.get('initial_object_xy_jitter_m',0),
                settings.get('initial_object_xy_jitter_m',0),2).tolist(),
            control_seed=int(rng.integers(2**30)),selection_seed=int(rng.integers(2**30))))
    return result


def runner(scene):
    if scene == 'reach_avoid':
        from .motion_reach_avoid import episode
    elif scene == 'maze':
        from .motion_maze import episode
    else:
        from .manipulation_episode import episode
    return episode


class Viewer:
    def __init__(self, dt):
        self.dt, self.handle, self.last = dt, None, None

    def __call__(self, model, data, step):
        import time
        if self.handle is None:
            import mujoco.viewer
            self.handle = mujoco.viewer.launch_passive(model, data)
            self.handle.cam.lookat[:] = [.55, 0, .15]
            self.handle.cam.distance = 1.65
            self.handle.cam.azimuth = 135
            self.handle.cam.elevation = -35
        if not self.handle.is_running():
            raise KeyboardInterrupt
        if self.last is not None:
            time.sleep(max(0, self.dt - (time.monotonic() - self.last)))
        self.handle.sync()
        self.last = time.monotonic()

    def close(self):
        if self.handle is not None:
            self.handle.close()
