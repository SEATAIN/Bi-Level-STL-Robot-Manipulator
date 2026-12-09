"""Strict contact and placement semantics for maze manipulation."""
import copy
import math
import numpy as np

VERSION = 'maze_pick_place_v1'
CONTRACT = dict(version=VERSION, finger_table_margin_m=.005,
                require_table_contact_for_placement=True,
                physical_support_certified=False)


def enabled(config):
    value = config.get('task_contract')
    if value is None:
        return False
    if value != CONTRACT:
        raise ValueError('Unknown or altered task contract')
    return True


def apply_config(original):
    config = copy.deepcopy(original)
    config['id'] = 'maze_pick_place'
    config['title'] = 'Maze Traversal with Pick and Place'
    config['task_contract'] = copy.deepcopy(CONTRACT)
    # Preserve predicates, tolerances, time windows, targets and optimizer settings.
    return config


def finger_table_margin(config):
    return CONTRACT['finger_table_margin_m'] if enabled(config) else config['collision_margin']


def pair_margins(model, pairs, config):
    """All other pairs, including palm/table and finger/walls, stay unchanged."""
    pairs = np.asarray(pairs, dtype=int).reshape(-1, 2)
    margins = np.full(len(pairs), float(config['collision_margin']))
    if not enabled(config):
        return margins
    table = model.geom('table').id
    fingers = {model.body(n).id for n in ('left_finger', 'right_finger')}
    selected = [table in pair and any(g != table and model.geom_bodyid[g] in fingers
                                     for g in pair) for pair in pairs]
    margins[np.asarray(selected, bool)] = finger_table_margin(config)
    return margins


def contact_gate(config, supported, *, xp=np):
    """Original support requirement, including when evaluated on an estimate."""
    enabled(config)  # Reject stale/unknown task metadata.
    values = xp.asarray(supported)
    return xp.where(values > .5, 1., -1.)
