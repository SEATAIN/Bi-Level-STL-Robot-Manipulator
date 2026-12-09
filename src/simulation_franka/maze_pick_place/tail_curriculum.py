"""Future-goal curriculum definitions and validation for native PPO."""
import copy

import numpy as np


BOUNDS = [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]
COURSES = [{'name': 'lesson_059',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.16},
  'training_stability_start_seconds': 68.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_060',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.14},
  'training_stability_start_seconds': 68.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_062',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.12},
  'training_stability_start_seconds': 66.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_065',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.1},
  'training_stability_start_seconds': 64.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_068',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.08},
  'training_stability_start_seconds': 62.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_071',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.06},
  'training_stability_start_seconds': 60.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]}]

FINE_E13_COURSE = {'name': 'lesson_061',
 'active_events': 5,
 'horizon_seconds': 70.0,
 'pickup_mode': 'lift',
 'obstacle_scale_z': 0.5,
 'require_selected_time_progress': True,
 'target_radii_m': {'E': 0.13},
 'training_stability_start_seconds': 66.0,
 'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]}
FINE_G64_COURSES = [{'name': 'lesson_063',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.115},
  'training_stability_start_seconds': 64.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_064',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.11},
  'training_stability_start_seconds': 64.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]}]
FINE_G62_COURSES = [{'name': 'lesson_066',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.095},
  'training_stability_start_seconds': 62.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_067',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.09},
  'training_stability_start_seconds': 62.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]}]
FINE_G61_COURSES = [{'name': 'lesson_069',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.075},
  'training_stability_start_seconds': 61.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_070',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.07},
  'training_stability_start_seconds': 61.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]}]
FINE_G58_COURSES = [{'name': 'lesson_072',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.055},
  'training_stability_start_seconds': 58.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_073',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.05},
  'training_stability_start_seconds': 58.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]}]
ALL_COURSES = [{'name': 'lesson_059',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.16},
  'training_stability_start_seconds': 68.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_060',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.14},
  'training_stability_start_seconds': 68.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_062',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.12},
  'training_stability_start_seconds': 66.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_065',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.1},
  'training_stability_start_seconds': 64.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_068',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.08},
  'training_stability_start_seconds': 62.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_071',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.06},
  'training_stability_start_seconds': 60.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_061',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.13},
  'training_stability_start_seconds': 66.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_063',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.115},
  'training_stability_start_seconds': 64.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_064',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.11},
  'training_stability_start_seconds': 64.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_066',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.095},
  'training_stability_start_seconds': 62.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_067',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.09},
  'training_stability_start_seconds': 62.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_069',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.075},
  'training_stability_start_seconds': 61.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_070',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.07},
  'training_stability_start_seconds': 61.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_072',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.055},
  'training_stability_start_seconds': 58.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]},
 {'name': 'lesson_073',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'E': 0.05},
  'training_stability_start_seconds': 58.0,
  'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]}]


def is_helper(stage):
    return stage in ALL_COURSES


def configure(config, stage):
    """Change only trainer-local future formula windows, never the task file."""
    if not is_helper(stage):
        if 'training_stability_start_seconds' in stage:
            raise ValueError('A future-G helper must exactly match a declared offline lesson')
        return
    clause = config['task_spec']['clauses'][6]
    if (clause['op'] != 'G' or clause['predicate'] != 'stable_C'
            or clause['interval'] != [58, 70]):
        raise ValueError('Future-goal helpers require the original stable_C window')
    start = stage['training_stability_start_seconds']
    clause['interval'][0] = start
    formula = config['task_spec']['formula']
    if 'G[58,70] stable_C' not in formula:
        raise ValueError('The native formula must explicitly identify its original G window')
    config['task_spec']['formula'] = formula.replace('G[58,70] stable_C', f'G[{start:g},70] stable_C')


def begin(trainer):
    trainer._tail_native_G = None
    trainer._tail_native_E = None


def observe(trainer, observations, obs, values):
    """Independently retain original G58..70 and E4cm on actual observations."""
    if not is_helper(trainer.stage_spec()):
        return
    count = len(observations)
    if getattr(trainer, '_tail_native_G', None) is None:
        trainer._tail_native_G = np.full(count, np.inf)
        trainer._tail_native_E = np.full(count, -np.inf)
    times = np.asarray([o['time'] for o in observations])
    trainer._tail_native_G = np.minimum(trainer._tail_native_G,
        np.where((times >= 58.) & (times <= 70.), values[:, 9], np.inf))
    center = np.asarray(trainer.config['target_centers'][trainer.config['target_names'].index('E')])
    native_E = np.minimum((trainer.config['target_radius']
        - np.linalg.norm(np.asarray(obs['tcp']) - center, axis=-1))
        / trainer.config['task']['distance_scale'], values[:, 11])
    trainer._tail_native_E = np.maximum(trainer._tail_native_E,
        np.where((times >= 59.) & (times <= 70.), native_E, -np.inf))


def annotate(trainer, result):
    stage = trainer.stage_spec()
    if not is_helper(stage):
        return
    scores = np.asarray(result[5].scores).copy()
    scores[:, 6] = trainer._tail_native_G
    scores[:, 7] = trainer._tail_native_E
    native_rho = scores.min(-1)
    diagnostic = trainer.collection_diagnostics
    diagnostic.update(offline_future_goal_auxiliary=True,
        auxiliary_E_radius_m=stage['target_radii_m']['E'],
        auxiliary_G_stable_interval=[stage['training_stability_start_seconds'], 70.],
        original_native_G58to70_pass_rate=float(np.mean(scores[:, 6] >= 0)),
        original_native_E4cm_pass_rate=float(np.mean(scores[:, 7] >= 0)),
        independently_original_native_STL_pass_rate=float(np.mean(native_rho >= 0)),
        independently_original_native_STL_scope=('conditional55to70' if diagnostic.get(
            'offline_contact_state_reset') else 'from_home0to70'),
        success_semantics='OFFLINE future-goal auxiliary: enlarged E region and declared G start, '
            'which may retain the original G58 window. '
            'Real32mm release/C and all other native conditions stay. Original E4cm/G58..70 '
            'independently recorded. Auxiliary success is not native mission/admission/formal success.')
    for case, native, rho in zip(diagnostic['episode_accounting'], scores, native_rho):
        case.update(independently_original_native_clause_scores=native.tolist(),
            independently_original_native_rho=float(rho), offline_future_goal_auxiliary=True)


def validate_helper(trainer):
    """Validate a future-goal curriculum lesson from the home state."""
    stage = trainer.stage_spec()
    if not is_helper(stage):
        raise ValueError('This validator requires a future-goal curriculum lesson')
    training_diag = copy.deepcopy(trainer.training_diagnostics)
    components = copy.deepcopy(trainer.training_components)
    cfg = trainer.config['tgpo']['curriculum']
    minimum = max(20, cfg['minimum_iterations'])
    trainer.stage_validation_passes = 0
    trainer.validation_batch_rates = []
    trainer.last_deployed_validation = dict(iteration=int(trainer.iteration),
        curriculum_task=stage['name'], validation_kind='future_goal_curriculum',
        actual_initial_seconds=0., actual_seconds_per_case=stage['horizon_seconds'],
        batches=[])
    try:
        for _ in range(2):
            result = trainer.collect(deterministic=True, select_times=True)
            rho, history = np.asarray(result[1]), result[5]
            accepted = (rho >= 0) & np.asarray(history.grounded).all(-1)
            rate = float(np.mean(accepted))
            trainer.collection_diagnostics.update(
                validation_goal_scope='future_goal_curriculum',
                validation_starts_at_home=True,
                minimum_policy_updates=minimum, validation_requires_pose_certificate=True)
            trainer.last_deployed_validation['batches'].append(dict(success_rate=rate,
                diagnostics=copy.deepcopy(trainer.collection_diagnostics)))
            trainer.validation_batch_rates.append(rate)
            if rate < cfg['promotion_success_rate'] or trainer.stage_iterations < minimum:
                break
            trainer.stage_validation_passes += 1
        return min(trainer.validation_batch_rates)
    finally:
        trainer.training_diagnostics = training_diag
        trainer.training_components = components


