"""Maze pick-and-place integration with payload-based Until guards."""
import hashlib
import copy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .. import manipulation as native
from .. import manipulation_training as base
from .. import manipulation_control as control
from .. import manipulation_study as study
from ..manipulation_common.runtime import support_at_C
from ..manipulation_common.temporal import EventToleranceFormula
from .temporal import CurrentGoalToleranceFormula
from . import tail_curriculum
from ..manipulation_common.control import ManipulationMPPI as PaperMPPI
from ..manipulation_common import training as recorded

_recorded_opening_stability_deferred = recorded.opening_stability_deferred

SCENE_ID = 'maze_pick_place'
_planner = base.ManipulationTGPO
_trainer = base.ManipulationTrainer
NativeBatch = base.NativeBatch  # Existing rollout_threads controls real batching.
_prediction = control.ManipulationPrediction
_hashes = study.source_hashes
_installed = False


ENTRY_LOCATION_COURSES = [{'name': 'lesson_012',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.16}},
 {'name': 'lesson_122',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.12}},
 {'name': 'lesson_123',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.08}},
 {'name': 'lesson_124',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.65, 0.005, 0.19],
  'target_radii_m': {'P': 0.06}},
 {'name': 'lesson_125',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.6, 0.005, 0.19]}]
EASY_ENTRY = {'name': 'lesson_022',
 'active_events': 3,
 'horizon_seconds': 42.0,
 'pickup_mode': 'lift',
 'training_target_P_m': [0.7, -0.015, 0.19],
 'target_radii_m': {'P': 0.12},
 'obstacle_scale_z': 0.5}
FINE_ENTRY_COURSES = [{'name': 'lesson_017',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.21},
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'training_time_bounds_seconds': [[6, 7], [12, 18], [18, 30]]},
 {'name': 'lesson_018',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.19},
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'training_time_bounds_seconds': [[6, 7], [12, 18], [18, 30]]},
 {'name': 'lesson_019',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.17},
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'training_time_bounds_seconds': [[6, 7], [12, 18], [18, 30]]},
 {'name': 'lesson_020',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.15},
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'training_time_bounds_seconds': [[6, 7], [12, 18], [18, 30]]},
 {'name': 'lesson_021',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.13},
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'training_time_bounds_seconds': [[6, 7], [12, 18], [18, 30]]},
 {'name': 'lesson_022',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.12},
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'training_time_bounds_seconds': [[6, 7], [12, 18], [18, 30]]}]
SHORT_ENTRY_COURSES = [{'name': 'lesson_014',
  'active_events': 3,
  'horizon_seconds': 18.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.25},
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'training_time_bounds_seconds': [[6, 7], [12, 17], [16, 18]],
  'training_B_deadline_seconds': 18.0,
  'training_P_deadline_seconds': 18.0},
 {'name': 'lesson_015',
  'active_events': 3,
  'horizon_seconds': 18.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.23},
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'training_time_bounds_seconds': [[6, 7], [12, 17], [16, 18]],
  'training_B_deadline_seconds': 18.0,
  'training_P_deadline_seconds': 18.0},
 {'name': 'lesson_016',
  'active_events': 3,
  'horizon_seconds': 22.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.21},
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'training_time_bounds_seconds': [[6, 7], [12, 17], [16, 22]],
  'training_B_deadline_seconds': 18.0,
  'training_P_deadline_seconds': 22.0}]
WALL_HEIGHT_COURSES = [{'name': 'lesson_126',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.12},
  'obstacle_scale_z': 0.75,
  'require_selected_time_progress': True},
 {'name': 'lesson_127',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.12},
  'obstacle_scale_z': 0.875,
  'require_selected_time_progress': True}]
WALL_HOLD_COURSES = [{'name': 'lesson_023',
  'active_events': 3,
  'horizon_seconds': 19.5,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.12},
  'obstacle_scale_z': 0.75,
  'require_selected_time_progress': True,
  'training_B_deadline_seconds': 19.5,
  'training_P_deadline_seconds': 19.5,
  'training_time_bounds_seconds': [[6, 7], [15, 18], [18, 19.5]]},
 {'name': 'lesson_128',
  'active_events': 3,
  'horizon_seconds': 22.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.12},
  'obstacle_scale_z': 0.75,
  'require_selected_time_progress': True,
  'training_B_deadline_seconds': 22.0,
  'training_P_deadline_seconds': 22.0,
  'training_time_bounds_seconds': [[6, 7], [15, 18], [18, 22.0]]}]
# A wide P ball can finish the entrance Until while still beside the
# lower wall. Teach the full entrance before retrying taller walls.
TIGHT_ENTRY_COURSES = [{'name': 'lesson_024',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.1},
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'training_time_bounds_seconds': [[6, 7], [15, 18], [18, 30]]},
 {'name': 'lesson_025',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.08},
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'training_time_bounds_seconds': [[6, 7], [15, 18], [18, 30]]},
 {'name': 'lesson_026',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.06},
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'training_time_bounds_seconds': [[6, 7], [15, 18], [18, 30]]},
 {'name': 'lesson_027',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.7, -0.015, 0.19],
  'target_radii_m': {'P': 0.04},
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'training_time_bounds_seconds': [[6, 7], [15, 18], [18, 30]]}]
NATIVE_FINAL_COURSES = [{'name': 'lesson_129', 'active_events': 3, 'horizon_seconds': 42.0, 'pickup_mode': 'lift'},
 {'name': 'lesson_130', 'active_events': 4, 'horizon_seconds': 58.0, 'pickup_mode': 'lift'},
 {'name': 'lesson_011', 'active_events': 5, 'horizon_seconds': 70.0, 'pickup_mode': 'lift'}]
# Complete the actual middle route and placement before raising walls.
# Low-wall P-only success permits a post-certificate return over the wall;
# it is not evidence of a safe complete trajectory with taller walls.
MOTION_FIRST_COURSES = [{'name': 'lesson_028',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.65, 0.005, 0.19],
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True},
 {'name': 'lesson_029',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'training_target_P_m': [0.6, 0.005, 0.19],
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True},
 {'name': 'lesson_033',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True},
 {'name': 'lesson_076',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True},
 {'name': 'lesson_075',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True},
 {'name': 'lesson_077',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.625,
  'require_selected_time_progress': True},
 {'name': 'lesson_082',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.75,
  'require_selected_time_progress': True},
 {'name': 'lesson_083',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.875,
  'require_selected_time_progress': True},
 {'name': 'lesson_078',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.65,
  'require_selected_time_progress': True},
 {'name': 'lesson_079',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.675,
  'require_selected_time_progress': True},
 {'name': 'lesson_080',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.7,
  'require_selected_time_progress': True},
 {'name': 'lesson_081',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.725,
  'require_selected_time_progress': True},
 {'name': 'lesson_084',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.925,
  'require_selected_time_progress': True},
 {'name': 'lesson_085',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.95,
  'require_selected_time_progress': True},
 {'name': 'lesson_086',
  'active_events': 5,
  'horizon_seconds': 70.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.975,
  'require_selected_time_progress': True}]
NATIVE_P_RADIUS_COURSES = [{'name': 'lesson_030',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'P': 0.08}},
 {'name': 'lesson_031',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'P': 0.06}},
 {'name': 'lesson_032',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'target_radii_m': {'P': 0.05}}]
C_PLACEMENT_COURSES = [{'name': 'lesson_034',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.2,
  'placement_transport_center_height_m': 0.19},
 {'name': 'lesson_131',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.16,
  'placement_transport_center_height_m': 0.19},
 {'name': 'lesson_132',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.12,
  'placement_transport_center_height_m': 0.19},
 {'name': 'lesson_133',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.08,
  'placement_transport_center_height_m': 0.19},
 {'name': 'lesson_134',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.19},
 {'name': 'lesson_135',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.15},
 {'name': 'lesson_136',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.11},
 {'name': 'lesson_043',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.07},
 {'name': 'lesson_044',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.04},
 {'name': 'lesson_053',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.025,
  'require_placement_support': True},
 {'name': 'lesson_054',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_opening_reference_min_m': 0.01,
  'placement_opening_bottom_max_m': 0.015},
 {'name': 'lesson_137',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_opening_reference_min_m': 0.03,
  'placement_opening_bottom_max_m': 0.015}]
C_FINE_HOVER_COURSES = [{'name': 'lesson_035',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.18,
  'placement_transport_center_height_m': 0.19},
 {'name': 'lesson_138',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.14,
  'placement_transport_center_height_m': 0.19},
 {'name': 'lesson_139',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.1,
  'placement_transport_center_height_m': 0.19},
 {'name': 'lesson_140',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.06,
  'placement_transport_center_height_m': 0.19}]
C_LOW_HOVER_COURSES = [{'name': 'lesson_036',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.16,
  'placement_transport_center_height_m': 0.1},
 {'name': 'lesson_037',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.14,
  'placement_transport_center_height_m': 0.1},
 {'name': 'lesson_038',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.12,
  'placement_transport_center_height_m': 0.1},
 {'name': 'lesson_039',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.1,
  'placement_transport_center_height_m': 0.1},
 {'name': 'lesson_040',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.08,
  'placement_transport_center_height_m': 0.1},
 {'name': 'lesson_041',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.06,
  'placement_transport_center_height_m': 0.1},
 {'name': 'lesson_141',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.1}]
C_LOWER_APPROACH_BRIDGE = {'name': 'lesson_042',
 'active_events': 4,
 'horizon_seconds': 58.0,
 'pickup_mode': 'lift',
 'obstacle_scale_z': 0.5,
 'require_selected_time_progress': True,
 'placement_transport_radius_m': 0.05,
 'placement_transport_center_height_m': 0.07}
C_BOTTOM_COURSES = [{'name': 'lesson_045',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.04,
  'placement_bottom_max_m': 0.035},
 {'name': 'lesson_046',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.04,
  'placement_bottom_max_m': 0.03},
 {'name': 'lesson_047',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.04,
  'placement_bottom_max_m': 0.025},
 {'name': 'lesson_048',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.04,
  'placement_bottom_max_m': 0.02},
 {'name': 'lesson_049',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.04,
  'placement_bottom_max_m': 0.015},
 {'name': 'lesson_050',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.035,
  'placement_bottom_max_m': 0.01},
 {'name': 'lesson_051',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.03,
  'placement_bottom_max_m': 0.005},
 {'name': 'lesson_052',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'placement_transport_radius_m': 0.04,
  'placement_transport_center_height_m': 0.026,
  'placement_bottom_max_m': 0.001}]
FULL_MISSION_LOCAL_COURSE = {'name': 'lesson_074',
 'active_events': 5,
 'horizon_seconds': 70.0,
 'pickup_mode': 'lift',
 'obstacle_scale_z': 0.5,
 'require_selected_time_progress': True,
 'training_full_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26], [50, 55], [59, 70]]}

# Offline aperture/height bridges. The native C clause and all original
# courses remain after these lessons; none of these proxies is a release score.
C_APERTURE_BRIDGE_COURSES = [{'name': 'lesson_055',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'defer_placement_stability': True,
  'placement_opening_reference_min_m': 0.005,
  'placement_opening_bottom_max_m': 0.015,
  'placement_opening_upright_angle_deg': 10.0},
 {'name': 'lesson_142',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'defer_placement_stability': True,
  'placement_opening_reference_min_m': 0.01,
  'placement_opening_bottom_max_m': 0.015,
  'placement_opening_upright_angle_deg': 10.0},
 {'name': 'lesson_143',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'defer_placement_stability': True,
  'placement_opening_reference_min_m': 0.01,
  'placement_opening_bottom_max_m': 0.005,
  'placement_opening_upright_angle_deg': 10.0},
 {'name': 'lesson_144',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'defer_placement_stability': True,
  'placement_opening_reference_min_m': 0.015,
  'placement_opening_bottom_max_m': 0.005,
  'placement_opening_upright_angle_deg': 10.0},
 {'name': 'lesson_056',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'defer_placement_stability': True,
  'placement_opening_reference_min_m': 0.02,
  'placement_opening_bottom_max_m': 0.005,
  'placement_opening_upright_angle_deg': 10.0},
 {'name': 'lesson_057',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'defer_placement_stability': True,
  'placement_opening_reference_min_m': 0.025,
  'placement_opening_bottom_max_m': 0.005,
  'placement_opening_upright_angle_deg': 10.0},
 {'name': 'lesson_058',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'defer_placement_stability': True,
  'placement_opening_reference_min_m': 0.03,
  'placement_opening_bottom_max_m': 0.005,
  'placement_opening_upright_angle_deg': 10.0}]

C_RELEASE_RELEVANT_COURSES = [{'name': 'lesson_055',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'defer_placement_stability': True,
  'placement_opening_reference_min_m': 0.005,
  'placement_opening_bottom_max_m': 0.015,
  'placement_opening_upright_angle_deg': 10.0},
 {'name': 'lesson_056',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'defer_placement_stability': True,
  'placement_opening_reference_min_m': 0.02,
  'placement_opening_bottom_max_m': 0.005,
  'placement_opening_upright_angle_deg': 10.0},
 {'name': 'lesson_057',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'defer_placement_stability': True,
  'placement_opening_reference_min_m': 0.025,
  'placement_opening_bottom_max_m': 0.005,
  'placement_opening_upright_angle_deg': 10.0},
 {'name': 'lesson_058',
  'active_events': 4,
  'horizon_seconds': 58.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'defer_placement_stability': True,
  'placement_opening_reference_min_m': 0.03,
  'placement_opening_bottom_max_m': 0.005,
  'placement_opening_upright_angle_deg': 10.0}]


def declared_aperture_courses(config):
    names={s['name'] for s in C_APERTURE_BRIDGE_COURSES}
    courses=[s for s in config['tgpo']['curriculum']['stages'] if s['name'] in names]
    if courses not in (C_APERTURE_BRIDGE_COURSES, C_RELEASE_RELEVANT_COURSES):
        raise ValueError('The aperture schedule must match a supported curriculum')
    return courses


def aperture_release_tcp_distance(config, stage):
    enabled=config['tgpo']['curriculum'].get('contact_state_reset', {}).get(
        'aperture_release_tcp_distance', False)
    if not isinstance(enabled, bool):
        raise ValueError('Auxiliary release distance eligibility must be boolean')
    return (enabled and stage in C_RELEASE_RELEVANT_COURSES
            and stage.get('placement_opening_reference_min_m', 0.)>=.02)


# Stricter offline joint-safety lessons give a signal before physical action
# clipping removes the effect of outward wrist commands. Final S is unchanged.
JOINT_HEADROOM_COURSES = [{'name': 'lesson_145',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'joint_margin_rad': 0.02,
  'training_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26]]},
 {'name': 'lesson_146',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'joint_margin_rad': 0.03,
  'training_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26]]},
 {'name': 'lesson_147',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'joint_margin_rad': 0.05,
  'training_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26]]},
 {'name': 'lesson_148',
  'active_events': 3,
  'horizon_seconds': 42.0,
  'pickup_mode': 'lift',
  'obstacle_scale_z': 0.5,
  'require_selected_time_progress': True,
  'joint_margin_rad': 0.1,
  'training_time_bounds_seconds': [[6, 7], [17.75, 18], [20, 26]]}]


B_REFRESHER_26 = {'name': 'lesson_149',
 'active_events': 2,
 'horizon_seconds': 26.0,
 'pickup_mode': 'lift',
 'training_target_P_m': [0.7, -0.015, 0.19],
 'target_radii_m': {'P': 0.12},
 'require_selected_time_progress': True}
B_REFRESHER = {'name': 'lesson_013',
 'active_events': 2,
 'horizon_seconds': 18.0,
 'pickup_mode': 'lift',
 'training_target_P_m': [0.7, -0.015, 0.19],
 'target_radii_m': {'P': 0.12},
 'require_selected_time_progress': True,
 'training_B_deadline_seconds': 18.0}


def training_target(config, stage):
    """Declared offline task location; never an online action or new event."""
    target=stage.get('training_target_P_m')
    if target is None:return None
    if stage not in ENTRY_LOCATION_COURSES+FINE_ENTRY_COURSES+SHORT_ENTRY_COURSES+WALL_HEIGHT_COURSES+WALL_HOLD_COURSES+TIGHT_ENTRY_COURSES+MOTION_FIRST_COURSES+[EASY_ENTRY,B_REFRESHER_26,B_REFRESHER]:
        raise ValueError('Only the declared offline P location/radius lessons are supported')
    return np.asarray(target, float)


def is_inner(config):
    return config.get('id') == SCENE_ID


def opening_stability_deferred(config, stage):
    """Reuse aperture-before-stability training only for declared maze manipulation proxies.

    The existing monitor and invariance penalty remain. Only auxiliary
    completion and its success reward defer G; every native lesson retains G.
    Other scenes keep their recorded implementation exactly.
    """
    if not is_inner(config):
        return _recorded_opening_stability_deferred(config, stage)
    deferred=stage.get('defer_placement_stability',False)
    if not deferred:
        return False
    if deferred is not True or stage not in C_APERTURE_BRIDGE_COURSES:
        raise ValueError('Stability deferral is restricted to declared offline aperture proxies')
    return True


def predicate_names(config):
    names = native.predicate_names(config)
    return names + ('transport_ok', 'entry_route') if is_inner(config) else names


def entry_route(config, position, *, xp=np):
    gate = config['inner_route']
    x, y = position[..., 0], position[..., 1]
    # Allowed union: below the lower wall, its right-hand entrance, or
    # already inside the middle corridor. Continuous paths cannot cross
    # the intervening band at the left side without negative robustness.
    return xp.maximum(xp.maximum(gate['lower_y_max_m'] - y,
                                  x - gate['entry_x_min_m']),
                      y - gate['middle_y_min_m']) / config['task']['distance_scale']


def entry_distance(config, position):
    """Offline Rdist metric for the task's allowed entrance homotopy.

For legal states this is the shortest planar path around the right edge
of the forbidden band, with height change distributed along its length.
For an already forbidden state, extend by returning below the band first;
the irreversible Until failure remains failed. No action is generated.
"""
    position=np.asarray(position,float)
    goal=np.asarray(config['target_centers'][config['target_names'].index('P')])
    gate=config['inner_route'];lower=gate['lower_y_max_m'];upper=gate['middle_y_min_m'];right=gate['entry_x_min_m']
    x,y=position[...,0],position[...,1]
    upper_corner=np.asarray([right,upper]);lower_corner=np.asarray([right,lower])
    tail=np.linalg.norm(goal[:2]-upper_corner)
    direct=np.linalg.norm(position[...,:2]-goal[:2],axis=-1)
    fraction=np.divide(upper-y,goal[1]-y,out=np.zeros_like(y),where=y<upper)
    crossing_x=x+fraction*(goal[0]-x)
    straight=(y>=upper)|(crossing_x>=right)
    via_upper=np.linalg.norm(position[...,:2]-upper_corner,axis=-1)+tail
    via_both=np.linalg.norm(position[...,:2]-lower_corner,axis=-1)+(upper-lower)+tail
    length=np.where(straight,direct,via_upper)
    length=np.where((y<=lower)&(x<right),via_both,length)
    invalid=(y>lower)&(y<upper)&(x<right)
    length=np.where(invalid,(y-lower)+(right-x)+(upper-lower)+tail,length)
    return np.sqrt(length**2+(position[...,2]-goal[2])**2)


def omitted_G_activation_count(formula, scores, step, substeps, pickup_mode):
    """Count G activations between the policy sample and the measured sample."""
    scores=np.asarray(scores)
    count=np.zeros(scores.shape[:-1],np.float32)
    if step<=0:
        return count
    start=((step-1)//substeps)*substeps
    for i,op in enumerate(formula.ops):
        if (op=='G' and start<formula.windows[i,0]<=step
                and not (pickup_mode=='approach' and i!=0)):
            count+=(scores[...,i]<0)
    return count


def measured_predicates(config, observation):
    values = native.measured_predicates(config, observation)
    if not is_inner(config):
        return values
    support = support_at_C(config, observation['object_position'],
                           observation['object_rotation'], observation['supported'])
    return np.r_[values, max(values[3], support),
                 entry_route(config, observation['object_position'])].astype(np.float32)


def native_batch_predicates(config, observations):
    values = native.native_batch_predicates(config, observations)
    if not is_inner(config):
        return values
    array = lambda name: np.asarray([o[name] for o in observations])
    support = support_at_C(config, array('object_position'), array('object_rotation'), array('supported'))
    return np.concatenate((values, np.maximum(values[:, 3], support)[:, None],
                           entry_route(config, array('object_position'))[:, None]), axis=-1).astype(np.float32)


class ManipulationPrediction(_prediction):
    def predicates(self, observation):
        values = super().predicates(observation)
        if not is_inner(self.config):
            return values
        support = support_at_C(self.config, observation['object_position'],
                               observation['object_rotation'], observation['supported'], xp=jnp)
        return jnp.concatenate((values, jnp.maximum(values[..., 3], support)[..., None],
            entry_route(self.config, observation['object_position'], xp=jnp)[..., None]), axis=-1)


class MinimumStdActor:
    """Existing diagonal Gaussian with configured per-coordinate log bounds.

    Neural mean, parameter tree, Gaussian likelihood and entropy formulas are
    unchanged. Delegate initialization so resumes retain every learned array.
    """
    def __init__(self, actor, minimum):
        minimum = np.asarray(minimum, float)
        if minimum.shape != (8,) or not np.isfinite(minimum).all() or np.any(minimum < -5.) or np.any(minimum > 1.):
            raise ValueError('Eight finite Gaussian log-std lower bounds in [-5,1] are required')
        self.actor = actor
        self.minimum = jnp.asarray(minimum, jnp.float32)

    def __getattr__(self, name):
        return getattr(self.actor, name)

    def apply(self, *args, **kwargs):
        mean, log_std = self.actor.apply(*args, **kwargs)
        return mean, jnp.maximum(log_std, self.minimum)


class ManipulationTGPO(_planner):
    def __init__(self, config, model):
        super().__init__(config, model)
        if is_inner(config):
            transition=config['tgpo'].get('grounding_transition','independent_flags')
            if transition not in ('independent_flags','current_goal_only'):
                raise ValueError('Unknown high-level temporal-certificate transition')
            formula_class=(CurrentGoalToleranceFormula if transition=='current_goal_only' else EventToleranceFormula)
            self.formula = formula_class(config['task_spec']['clauses'],
                config['control_dt'], config['task']['horizon'], predicate_names(config),
                config['tgpo']['tolerance_seconds_by_event'])
            self.advance = jax.jit(self.formula.advance, static_argnames=('tolerance',))
            minimum = config['tgpo'].get('minimum_actor_log_std')
            if minimum is not None:
                self.actor = MinimumStdActor(self.actor, minimum)

    def reward_distance(self, observations, history, active_events, curriculum=None):
        result=super().reward_distance(observations,history,active_events,curriculum)
        placement_gain=self.config['tgpo']['reward'].get('placement_tcp_distance_gain',0.)
        placement_scope=self.config['tgpo']['reward'].get('placement_tcp_distance_scope','phase')
        if not np.isfinite(placement_gain) or placement_gain<0:
            raise ValueError('Placement TCP distance gain must be finite and nonnegative')
        if placement_scope not in ('phase','supported_pending','supported_relative_pending','supported_clearance_pending','supported_clearance_last_goal'):
            raise ValueError('Unknown placement TCP distance scope')
        auxiliary=(curriculum or {})
        release_aperture=aperture_release_tcp_distance(self.config, auxiliary)
        if (placement_gain and active_events>=4
                and 'placement_transport_radius_m' not in auxiliary
                and ('placement_opening_reference_min_m' not in auxiliary or release_aperture)):
            # A supported payload can stay at C while the tool keeps descending.
            # Include the tool's Euclidean release-pose distance in the same
            # task-state Rdist; no pose, command or physical atom is overwritten.
            progress=np.cumprod(np.asarray(history.grounded)[...,:active_events].astype(int),axis=-1).sum(-1)
            phase=np.minimum(progress,active_events-1)
            deadline=self.formula.windows[self.formula.event_indices[active_events-1],1]
            pending=(phase==3)&(np.asarray(history.step)<deadline)
            if placement_scope in ('supported_pending','supported_relative_pending','supported_clearance_pending','supported_clearance_last_goal'):
                # Preserve all carry/descent rewards. This cue exists only
                # after real, upright support at C and before its certificate.
                supported=support_at_C(self.config,
                    np.asarray([o['object_position'] for o in observations]),
                    np.asarray([o['object_rotation'] for o in observations]),
                    np.asarray([o['supported'] for o in observations]))>=0
                eligible=supported&(progress==3)
                if placement_scope=='supported_clearance_last_goal' and active_events==4:
                    # C remains the last distance goal after its certificate.
                    # Keep its clearance cue to58s, including if the object
                    # subsequently tips or loses support; breaking stability
                    # must not deactivate the last-goal distance again.
                    eligible=eligible|(progress>=4)
                pending=pending&eligible
            if placement_scope in ('supported_relative_pending','supported_clearance_pending','supported_clearance_last_goal'):
                offset=np.asarray(self.config['tgpo']['reward']['placement_tcp_offset_m'],float)
                if offset.shape!=(3,) or not np.isfinite(offset).all():
                    raise ValueError('Placement TCP offset must be a finite three-vector')
                target=np.asarray([o['object_position'] for o in observations])+offset
            else:
                target=np.asarray(self.config['target_centers'][self.config['target_names'].index(self.config['manipulation']['place'])])
            tcp=np.asarray([o['tcp'] for o in observations])
            if placement_scope in ('supported_clearance_pending','supported_clearance_last_goal'):
                # The release pose is a set, not a fixed tool-to-box offset.
                # A valid grasp can have a different horizontal/vertical
                # offset. Do not reward pushing it down toward a point or
                # penalize first support while the tool is already high enough.
                distance=np.maximum(0.,target[:,2]-tcp[:,2])
            else:
                distance=np.linalg.norm(tcp-target,axis=-1)
            result=result-np.where(pending,placement_gain*distance,0.)
        finish_gain=self.config['tgpo']['reward'].get('finish_release_distance_gain',0.)
        if not np.isfinite(finish_gain) or finish_gain<0:
            raise ValueError('Finish release distance gain must be finite and nonnegative')
        if finish_gain and active_events==5:
            # The existing E goal requires both position and actual release.
            # As in the native C distance, shape commanded opening continuously;
            # actual fingers/contact/held still determine every STL certificate.
            progress=np.cumprod(np.asarray(history.grounded)[...,:5].astype(int),axis=-1).sum(-1)
            deadline=self.formula.windows[self.formula.event_indices[4],1]
            pending=(progress>=4)&(np.asarray(history.step)<deadline)
            aperture=np.asarray([o['opening_reference'] for o in observations])
            result=result-np.where(pending,finish_gain*np.maximum(0.,.04-aperture),0.)
        mode=self.config['tgpo']['reward'].get('route_distance')
        if mode is None:return result
        if mode not in ('entry_geodesic','entry_geodesic_pending'):
            raise ValueError('Unknown explicit offline route distance')
        flags=np.asarray(history.grounded)[...,:active_events]
        progress=np.cumprod(flags.astype(int),axis=-1).sum(-1)
        phase=np.minimum(progress,active_events-1)
        position=np.asarray([o['object_position'] for o in observations])
        target=np.asarray(self.config['target_centers'][self.config['target_names'].index('P')])
        correction=entry_distance(self.config,position)-np.linalg.norm(position-target,axis=-1)
        if mode=='entry_geodesic':
            return result-np.where(phase==2,correction,0.)
        # The entrance Until guard ends at P. Capping progress to the last
        # active goal incorrectly kept its geodesic extension alive after
        # P in a three-event prefix, rewarding retreat below the wall.
        # Once P is certified, inherit the last-goal-centre distance; use
        # the same deadline mask as the underlying Eq.(12) distance term.
        last_clause=self.formula.event_indices[active_events-1]
        pending=(active_events>=3)&(progress==2)&(
            np.asarray(history.step)<self.formula.windows[last_clause,1])
        return result-np.where(pending,correction,0.)


class ManipulationMPPI(PaperMPPI):
    def _advance_flags(self, flags, values, step, allocation, observed=False):
        # Same manuscript r_i threshold for observed and sample-local flags.
        return super()._advance_flags(flags, values, step, allocation, observed=False)


def source_hashes():
    result = _hashes()
    root = Path(__file__).resolve().parents[1]
    for folder in ('manipulation_common', 'maze_pick_place'):
        for path in sorted((root / folder).glob('*.py')):
            result[str(path.relative_to(root.parent))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def same_native_full_time_support_expansion(config, previous_stage, next_stage):
    """Reuse raw full-task rho proposals only when the identical native support grows."""
    stages = config['tgpo']['curriculum']['stages']
    if (not is_inner(config) or next_stage != previous_stage + 1
            or not 0 <= previous_stage < next_stage < len(stages)):
        return False
    global_course = {k: copy.deepcopy(v) for k, v in FULL_MISSION_LOCAL_COURSE.items()
                     if k != 'training_full_time_bounds_seconds'}
    global_course['name'] = MOTION_FIRST_COURSES[4]['name']
    if stages[previous_stage] != FULL_MISSION_LOCAL_COURSE or stages[next_stage] != global_course:
        return False
    if '5' in config['tgpo']['curriculum'].get('training_time_bounds_seconds_by_active_events', {}):
        return False  # An additional five-event override is not the native global domain.
    # Both courses have the same five native events, all eight clauses,
    # actual32mm release, full70s horizon, geometry and physical constraints.
    dt = config['control_dt']
    before = np.asarray(stages[previous_stage]['training_full_time_bounds_seconds'], float) / dt
    after = np.asarray([c['interval'] for c in config['task_spec']['clauses'] if c['op'] != 'G'], float) / dt
    return bool(before.shape == after.shape == (5, 2)
                and np.isfinite(before).all() and np.isfinite(after).all()
                and np.allclose(before, np.rint(before), atol=1e-7, rtol=0)
                and np.allclose(after, np.rint(after), atol=1e-7, rtol=0)
                and np.all(after[:, 0] <= before[:, 0]) and np.all(after[:, 1] >= before[:, 1]))


class NativeTrainer(recorded.NativeTrainer):
    def __init__(self, config, output, **kwargs):
        if not is_inner(config):
            raise ValueError('This trainer is scoped to the separate maze manipulation experiment')
        _trainer.__init__(self, config, output, **kwargs)
        self.sources = {p.removeprefix('simulation_franka/'): v for p, v in source_hashes().items()}
        self.training_components, self.training_diagnostics = {}, {}
        self._time_sampling_signature = None
        self._target_sampling_signature = None
        self.archive_sources()


    def configure_time_curriculum_sampler(self):
        stage=self.stage_spec()
        target=training_target(self.config,stage)
        deadline=stage.get('training_B_deadline_seconds')
        p_deadline=stage.get('training_P_deadline_seconds')
        bounds=stage.get('training_time_bounds_seconds')
        full_bounds=stage.get('training_full_time_bounds_seconds')
        if full_bounds is not None and stage!=FULL_MISSION_LOCAL_COURSE and not tail_curriculum.is_helper(stage):
            raise ValueError('Full-task neighbourhood is scoped to its declared nonfinal offline lesson')
        signature=(tuple(target) if target is not None else ('native_targets',),deadline,p_deadline,
                   None if bounds is None else tuple(tuple(pair) for pair in bounds),
                   None if full_bounds is None else tuple(tuple(pair) for pair in full_bounds),
                   stage.get('training_stability_start_seconds'),
                   tuple(sorted(stage.get('target_radii_m', {}).items())))
        if signature==self._target_sampling_signature:return
        if recorded.full_time_training_domain(self.config,self.stage_spec()) is not None:
            raise ValueError('Location curriculum does not combine with full-task time support overrides')
        config=copy.deepcopy(self.config)
        tail_curriculum.configure(config, stage)
        if target is not None:
            config['target_centers'][config['target_names'].index('P')]=target.tolist()
        if bounds is not None:
            if stage not in FINE_ENTRY_COURSES+SHORT_ENTRY_COURSES+WALL_HOLD_COURSES+TIGHT_ENTRY_COURSES+JOINT_HEADROOM_COURSES:
                raise ValueError('Per-lesson time supports are scoped to declared offline entrance lessons')
            config['tgpo']['curriculum']['training_time_bounds_seconds_by_active_events']['3']=copy.deepcopy(bounds)
        if deadline is not None:
            valid_B=((stage in [B_REFRESHER]+SHORT_ENTRY_COURSES and deadline==18.)
                     or (stage in WALL_HOLD_COURSES and deadline==stage['horizon_seconds']))
            if not valid_B:
                raise ValueError('Only the declared offline B18s deadline lesson is supported')
            config['task_spec']['clauses'][2]['interval'][1]=deadline
            config['task_spec']['formula']=config['task_spec']['formula'].replace('lower_lane U[0,26]',f'lower_lane U[0,{deadline:g}]')
        if p_deadline is not None:
            if stage not in SHORT_ENTRY_COURSES+WALL_HOLD_COURSES or p_deadline!=stage['horizon_seconds']:
                raise ValueError('A shorter P deadline requires a declared short offline entrance lesson')
            config['task_spec']['clauses'][3]['interval'][1]=p_deadline
            # Other prefix supports refer to native P<=42 and are inactive
            # in this local shortened planner. Restore them on the next lesson.
            config['tgpo']['curriculum']['training_time_bounds_seconds_by_active_events']={'3':copy.deepcopy(bounds)}
            config['task_spec']['formula']=config['task_spec']['formula'].replace(
                '(outside_C & entry_route) U[0,42]',f'(outside_C & entry_route) U[0,{p_deadline:g}]')
        # Rebuild only the target-conditioned planner. No physics, neural
        # parameters, optimizer state or actions are replaced. The ordinary
        # features contain the actual current lesson target coordinates.
        self.planner=ManipulationTGPO(config,self.plant.model)
        if full_bounds is not None:
            seconds=np.asarray(full_bounds,float)
            grid=np.rint(seconds/self.config['control_dt']).astype(np.int32)
            original=np.asarray(self.planner.formula.event_domain)
            if (grid.shape!=original.shape or not np.isfinite(seconds).all()
                    or not np.allclose(seconds/self.config['control_dt'],grid,atol=1e-7,rtol=0)
                    or np.any(grid[:,0]>grid[:,1]) or np.any(grid[:,0]<original[:,0])
                    or np.any(grid[:,1]>original[:,1])
                    or np.any(np.maximum.accumulate(grid[:,0])>grid[:,1])):
                raise ValueError('Offline full-task samples must remain ordered on-grid subsets of original windows')
            # Trainer-local sampling only. A new planner is built when this
            # lesson ends; ordinary full-task and online domains stay original.
            self.planner.offline_prefix_domains[5]=jnp.asarray(grid)
        self._target_sampling_signature=signature

    def collect(self, deterministic=False, select_times=False):
        self._aux_joint_margin_minima=None
        tail_curriculum.begin(self)
        align_G=self.config['tgpo']['reward'].get('align_G_activation_sample',False)
        if not align_G:
            result=super().collect(deterministic=deterministic,select_times=select_times)
        else:
            # This can rebuild the planner on the first collection or a
            # lesson transition. Attach the recorder to the final instance.
            self.configure_time_curriculum_sampler()
            p=self.planner
            substeps=round(self.config['tgpo']['policy_dt']/self.config['control_dt'])
            horizon=round(self.stage_spec()['horizon_seconds']/self.config['control_dt'])
            original_advance=p.advance
            missed={}
            sample=0
            starts=[int(p.formula.windows[i,0]) for i,op in enumerate(p.formula.ops)
                    if op=='G' and p.formula.windows[i,0]>0]
            def advance_with_activation_record(*args,**kwargs):
                nonlocal sample
                h=original_advance(*args,**kwargs)
                start=((sample-1)//substeps)*substeps if sample>0 else 0
                if any(start<a<=sample for a in starts):
                    if not np.all(np.asarray(h.step)==sample):
                        raise RuntimeError('Reward sample counter must match the observed STL step')
                    count=omitted_G_activation_count(p.formula,h.scores,sample,substeps,
                                                    self.stage_spec().get('pickup_mode'))
                    index=(sample-1)//substeps
                    missed[index]=missed.get(index,np.zeros(self.batch_size,np.float32))+count
                sample+=1
                return h
            p.advance=advance_with_activation_record
            try:
                result=super().collect(deterministic=deterministic,select_times=select_times)
            finally:
                p.advance=original_advance
            if sample!=horizon+1:
                raise RuntimeError('Activation accounting requires one STL update per observed sample')
            data,*rest=result
            correction=np.zeros(data['reward'].shape,np.float32)
            weight=self.config['tgpo']['reward']['invariance']*self.config['tgpo']['reward']['scale']/substeps
            for index,count in missed.items():
                correction[index]+=weight*count
            data={**data,'reward':data['reward']+jnp.asarray(correction)}
            total=correction.sum(0)
            cases=self.collection_diagnostics['episode_accounting']
            for case,delta in zip(cases,total):
                case['return_scaled']+=float(delta)
                case['reward_components_scaled']['invariance']+=float(delta)
                case['G_activation_correction_scaled']=float(delta)
            scale=self.config['tgpo']['reward']['scale']
            unscaled=np.asarray([case['reward_components_scaled']['invariance']/scale for case in cases])
            detail=dict(unscaled_mean=float(unscaled.mean()),unscaled_std=float(unscaled.std()),
                        unscaled_min=float(unscaled.min()),unscaled_max=float(unscaled.max()),
                        scaled_mean=float(unscaled.mean()*scale))
            self.collection_diagnostics['reward_components']['invariance']=detail
            if not deterministic:
                self.training_components['invariance']=detail
            reconstructed=np.asarray([sum(case['reward_components_scaled'].values()) for case in cases])
            if not np.allclose(reconstructed,np.asarray(data['reward']).sum(0),atol=.02,rtol=2e-5):
                raise RuntimeError('Aligned invariance components must reconstruct actual collected rewards')
            self.collection_diagnostics.update(G_activation_sample_aligned=True,
                G_activation_correction_scaled_mean=float(total.mean()),
                G_activation_sample_indices=list(missed))
            result=(data,*rest)
        minimum=self.config['tgpo'].get('minimum_actor_log_std')
        if minimum is not None:
            parameter_std=np.exp(np.clip(np.asarray(self.actor.params['params']['log_std']),-5.,1.))
            effective_std=np.maximum(parameter_std,np.exp(np.asarray(minimum,np.float32)))
            self.collection_diagnostics.update(
                collection_actor_parameter_latent_std=parameter_std.tolist(),
                collection_actor_latent_std=effective_std.tolist(),
                actor_minimum_log_std=list(minimum))
        deadline=self.stage_spec().get('training_B_deadline_seconds')
        if deadline is not None:
            self.collection_diagnostics.update(offline_B_deadline_seconds=deadline,
                native_B_deadline_seconds=self.config['task_spec']['clauses'][2]['interval'][1],
                success_semantics=f'Native safety and physical4cm B with declared stricter offline{deadline:g}s B deadline; not the full task')
        if self.stage_spec().get('training_P_deadline_seconds') is not None:
            self.collection_diagnostics.update(offline_P_deadline_seconds=self.stage_spec()['training_P_deadline_seconds'],
                native_P_deadline_seconds=42.,success_semantics='Explicit short-horizon offline P proxy with actual grasp, native B4cm, safety/custody and ordered certificates; not full70s or original20cm validation')
        scaled=self.stage_spec().get('obstacle_scale_xy',1.)!=1 or self.stage_spec().get('obstacle_scale_z',1.)!=1
        self.collection_diagnostics.update(
            safety_geometry_scope='offline_scaled_training_obstacles_not_formal20cm' if scaled else 'original20cm_obstacles',
            native_training_threads=self.plant.threads,
            original_safety_field_meaning='No additive safety slack in recorded training geometry; scaled lessons are not original20cm validation')
        if self.stage_spec() in C_BOTTOM_COURSES:
            self.collection_diagnostics.update(
                offline_C_bottom_ceiling_m=self.stage_spec()['placement_bottom_max_m'],
                offline_C_hover_center_height_m=self.stage_spec()['placement_transport_center_height_m'],
                success_semantics='Auxiliary held-near-C and measured bottom-clearance proxy; not actual support or native release. Real support/release remain separate unchanged later lessons.')
        if self.stage_spec()==FULL_MISSION_LOCAL_COURSE:
            self.collection_diagnostics.update(
                offline_full_task_time_bounds_seconds=copy.deepcopy(self.stage_spec()['training_full_time_bounds_seconds']),
                success_semantics='All original native five-event70s clauses and real release/stability/E;10cm training walls and variable local timing support, not original20cm formal results.')
        if self.stage_spec() in C_APERTURE_BRIDGE_COURSES:
            self.collection_diagnostics.update(
                offline_aperture_proxy=True,
                aperture_proxy_reference_goal_m=self.stage_spec()['placement_opening_reference_min_m'],
                aperture_proxy_bottom_ceiling_m=self.stage_spec()['placement_opening_bottom_max_m'],
                success_semantics='Offline aperture/height/upright component from home, before native stability. Existing G monitor/penalty retained; G is deferred only for this auxiliary completion/success reward. Not native C release or formal task success.')
        if self.stage_spec() in JOINT_HEADROOM_COURSES:
            margin=self.stage_spec()['joint_margin_rad']
            minima=np.asarray(self._aux_joint_margin_minima)
            self.collection_diagnostics.update(
                auxiliary_joint_margin_rad=margin,
                auxiliary_joint_safety_pass_rate=self.collection_diagnostics['safety_pass_rate'],
                minimum_actual_joint_margin_rad=float(minima.min()),
                mean_minimum_actual_joint_margin_rad=float(minima.mean()),
                original_safety_field_meaning='Unmodified native S in current training geometry; separate from stricter offline joint-margin S.',
                success_semantics='Explicit stricter-joint-S offline nativeP4/42s prefix; not original20cm/full70 success. Original native safety recorded independently.')
            for case,minimum in zip(self.collection_diagnostics['episode_accounting'],minima):
                case.update(minimum_joint_limit_margin_rad=float(minimum),
                    auxiliary_joint_margin_pass=bool(minimum>=margin))
        tail_curriculum.annotate(self, result)
        if not deterministic:self.training_diagnostics=copy.deepcopy(self.collection_diagnostics)
        return result

    def measured_values(self, observations, obs, *, geometry=True):
        values=super().measured_values(observations,obs,geometry=geometry)
        target=training_target(self.config,self.stage_spec())
        if target is not None:
            radius=self.stage_spec().get('target_radii_m',{}).get('P',self.config['target_radius'])
            values[:,6]=(radius-np.linalg.norm(np.asarray(obs['object_position'])-target,axis=-1))/self.config['task']['distance_scale']
        margin=self.stage_spec().get('joint_margin_rad')
        if margin is not None:
            if self.stage_spec() not in JOINT_HEADROOM_COURSES:
                raise ValueError('Stricter joint S is scoped to declared nonfinal offline lessons')
            q=np.asarray(obs['q']);limits=self.plant.model.jnt_range[:7]
            minimum=np.minimum(q-limits[:,0],limits[:,1]-q).min(-1)
            previous=getattr(self,'_aux_joint_margin_minima',None)
            self._aux_joint_margin_minima=(minimum.copy() if previous is None or previous.shape!=minimum.shape
                                          else np.minimum(previous,minimum))
            # super() retained current_original_safety for independent native
            # accounting. Only the offline lesson's S column becomes stricter.
            values[:,0]=np.minimum(values[:,0],(minimum-margin)/self.config['task']['distance_scale'])
        tail_curriculum.observe(self, observations, obs, values)
        return values

    def train_iteration(self):
        # Keep conditional suffix budgets distinct from native-from-home data.
        original = base.append_training_record
        original_elites = base.rho_ranked_elites
        previous_stage = self.stage
        capture_elites = same_native_full_time_support_expansion(
            self.config, previous_stage, previous_stage + 1)
        captured = {}
        def tracked_elites(*args, **kwargs):
            result = original_elites(*args, **kwargs)
            captured['value'] = result
            return result
        def with_physical_budget(path, record):
            diag = self.training_diagnostics
            if (capture_elites and record['promoted']
                    and same_native_full_time_support_expansion(self.config, previous_stage, self.stage)):
                times, scores = captured['value']
                valid = np.isfinite(np.asarray(scores))
                domain = np.rint(np.asarray(FULL_MISSION_LOCAL_COURSE[
                    'training_full_time_bounds_seconds']) / self.config['control_dt']).astype(np.int32)
                selected = np.asarray(times)[valid]
                if (np.any(selected < domain[:, 0]) or np.any(selected > domain[:, 1])
                        or np.any(np.diff(selected, axis=-1) < 0)):
                    raise ValueError('Retained full-task proposals must remain inside their observed local support')
                self.elite_times, self.elite_scores = times, scores
                diag.update(same_full_task_rho_elites_retained_on_time_expansion=True,
                    native_full_time_expansion_retained_finite_proposals=int(valid.sum()),
                    native_full_time_expansion_scope='Identical native eight-clause full70/10cm task; only legal sampling support expands. Raw observed rho unchanged; no action or physical state reused.')
            record['actual_native_seconds_per_case'] = diag.get(
                'actual_native_seconds_per_case', record['task_prefix_seconds'])
            record['actual_native_control_steps_per_case'] = diag.get(
                'actual_native_control_steps_per_case',
                round(record['task_prefix_seconds'] / self.config['control_dt']))
            record['training_initial_time_seconds'] = diag.get('reset_start_seconds', 0.)
            recorded_stage = self.config['tgpo']['curriculum']['stages'][record['curriculum_stage']]
            proxy='placement_opening_reference_min_m' in recorded_stage
            record['offline_aperture_proxy']=proxy
            record['offline_placement_stability_deferred']=diag.get('offline_placement_stability_deferred',False)
            record['offline_aperture_release_tcp_distance']=aperture_release_tcp_distance(self.config, recorded_stage)
            diag['offline_aperture_release_tcp_distance']=record['offline_aperture_release_tcp_distance']
            record['training_success_scope'] = (
                'from_home_aperture_proxy' if proxy else
                'native_from_home')
            if tail_curriculum.is_helper(recorded_stage):
                record.update(offline_future_goal_auxiliary=True,
                    auxiliary_E_radius_m=recorded_stage['target_radii_m']['E'],
                    auxiliary_G_start_seconds=recorded_stage['training_stability_start_seconds'],
                    training_success_scope='from_home_future_goal_auxiliary',
                    independently_original_native_STL_pass_rate=diag['independently_original_native_STL_pass_rate'])
            diag['post_update_learned_latent_sigma']=np.exp(np.clip(
                np.asarray(self.actor.params['params']['log_std']), -5., 1.)).tolist()
            return original(path, record)
        base.append_training_record = with_physical_budget
        if capture_elites:
            base.rho_ranked_elites = tracked_elites
        try:
            return super().train_iteration()
        finally:
            base.append_training_record = original
            if capture_elites:
                base.rho_ranked_elites = original_elites

    def validate_deployed(self):
        if tail_curriculum.is_helper(self.stage_spec()):
            return tail_curriculum.validate_helper(self)
        rate=super().validate_deployed()
        stage=self.stage_spec()
        if stage.get('require_selected_time_progress',False):
            if stage not in [B_REFRESHER_26,B_REFRESHER,C_LOWER_APPROACH_BRIDGE,FULL_MISSION_LOCAL_COURSE]+JOINT_HEADROOM_COURSES+FINE_ENTRY_COURSES+SHORT_ENTRY_COURSES+WALL_HEIGHT_COURSES+WALL_HOLD_COURSES+TIGHT_ENTRY_COURSES+MOTION_FIRST_COURSES+NATIVE_P_RADIUS_COURSES+C_PLACEMENT_COURSES+C_FINE_HOVER_COURSES+C_LOW_HOVER_COURSES+C_BOTTOM_COURSES+C_APERTURE_BRIDGE_COURSES:
                raise ValueError('Selected-time training admission requires a declared refresher or entrance lesson')
            count=stage['active_events']
            # A complete height-initialization lesson has no subgoal after E.
            # Its true final-event window is already checked by the original
            # full STL score. Keep the preceding certificates so A/B/P/C really
            # advance the learned policy, but do not impose an extra sampled-E
            # timing constraint on a trajectory satisfying the entire mission.
            terminal_by_original_STL=(count==5 and stage in MOTION_FIRST_COURSES[5:])
            required_count=count-1 if terminal_by_original_STL else count
            rates=[]
            self.last_deployed_validation['acceptance']=('offline_full70_STL_and_preceding_time_certificates'
                if terminal_by_original_STL else 'offline_native_B_STL_and_selected_time_certificate'
                if count==2 else 'offline_C_training_STL_and_selected_time_certificates'
                if count==4 else 'offline_scaled_full_task_STL_and_selected_time_certificates'
                if count==5 else 'offline_entrance_STL_and_selected_time_certificates')
            for batch in self.last_deployed_validation['batches']:
                diagnostic=batch['diagnostics'];cases=diagnostic['episode_accounting']
                joint=float(np.mean([c['active_prefix_rho']>=0 and all(c['grounded_events'][:required_count]) for c in cases]))
                diagnostic['original_stage_STL_success_rate']=batch['success_rate']
                diagnostic['offline_selected_time_joint_success_rate']=joint
                if terminal_by_original_STL:
                    diagnostic['offline_all_selected_time_joint_success_rate']=float(np.mean([
                        c['active_prefix_rho']>=0 and all(c['grounded_events'][:count]) for c in cases]))
                    diagnostic['required_selected_time_event_count']=required_count
                    diagnostic['terminal_sampled_time_certificate_used_for_admission']=False
                    diagnostic['offline_admission_revision']='full70_terminal_original_STL_v1'
                if count==2:diagnostic['refresher_selected_time_joint_success_rate']=joint
                diagnostic['validation_acceptance']=self.last_deployed_validation['acceptance']
                diagnostic['validation_requires_pose_certificate']=True
                batch['success_rate']=joint;rates.append(joint)
            self.validation_batch_rates=rates
            threshold=self.config['tgpo']['curriculum']['promotion_success_rate']
            self.stage_validation_passes=(2 if len(rates)==2 and min(rates)>=threshold else 0)
            rate=min(rates)
        scope=('offline_P_location_proxy' if training_target(self.config,stage) is not None else
               'offline_P_radius_proxy' if 'P' in stage.get('target_radii_m',{}) else
               'native4cm_full_task' if stage['active_events']==5 and stage['horizon_seconds']==70 else
               'native4cm_task_prefix')
        if stage in MOTION_FIRST_COURSES and training_target(self.config,stage) is None:
            scope='offline_scaled_geometry_native_task_not_formal20cm'
        if stage in C_PLACEMENT_COURSES+C_FINE_HOVER_COURSES+C_LOW_HOVER_COURSES+[C_LOWER_APPROACH_BRIDGE]:
            scope=('offline_C_opening_reference_proxy_not_native_release'
                   if 'placement_opening_reference_min_m' in stage else
                   'offline_held_C_transport_or_touchdown_proxy_not_native_release')
        if stage in C_BOTTOM_COURSES:
            scope='offline_held_C_bottom_clearance_proxy_not_support_or_release'
        if stage in C_APERTURE_BRIDGE_COURSES:
            scope='offline_aperture_component_before_native_stability_not_native_release'
        if stage==FULL_MISSION_LOCAL_COURSE:
            scope='offline_native_full70_local_time_support_wall10cm_not_formal20cm'
        if stage in JOINT_HEADROOM_COURSES:scope='offline_stricter_joint_margin_nativeP4_prefix_not_full70_or_formal20cm'
        if stage==B_REFRESHER_26:scope='native4cm_B_prefix_with_selected_time_training_certificate'
        if stage==B_REFRESHER:scope='offline_stricter18s_B4cm_prefix_with_selected_time_training_certificate'
        for batch in self.last_deployed_validation['batches']:
            batch['diagnostics']['validation_goal_scope']=scope
        return rate


    def restore(self):
        """Resume a checkpoint from the same configuration and source tree."""
        from flax import serialization
        payload = serialization.msgpack_restore((self.output/'checkpoint.msgpack').read_bytes())
        if payload['fingerprint'] != self.fingerprint:
            raise ValueError('Resume requires the same training configuration')
        result = super().restore()
        self.stage_iterations = int(payload['stage_iterations'])
        return result


def install():
    global _installed
    if _installed:
        return
    base.predicate_names = predicate_names
    base.measured_predicates = measured_predicates
    base.native_batch_predicates = native_batch_predicates
    base.ManipulationTGPO = ManipulationTGPO
    base.ManipulationTrainer = NativeTrainer
    recorded.predicate_names = predicate_names
    recorded.native_batch_predicates = native_batch_predicates
    recorded.opening_stability_deferred = opening_stability_deferred
    control.ManipulationPrediction = ManipulationPrediction
    control.ManipulationTGPO = ManipulationTGPO
    control.ManipulationMPPI = ManipulationMPPI
    study.measured_predicates = measured_predicates
    study.ManipulationMPPI = ManipulationMPPI
    study.source_hashes = source_hashes
    _installed = True
