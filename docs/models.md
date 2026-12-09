# Pretrained models

The `models/` directory contains the final parameters for the four supported tasks:

| Task | Model |
|---|---|
| Reach and avoidance | `reach_avoid.msgpack` |
| Reach and avoidance with pick and place | `reach_avoid_pick_place.msgpack` |
| Maze traversal | `maze.msgpack` |
| Maze traversal with pick and place | `maze_pick_place.msgpack` |

Methods 11 and 10 use the same Actor, Critic and saved time-selection Elite arrays. Method 01 does not load a model. Model hashes are checked by `python run.py check`.

These are pretrained models for direct evaluation. The separate `train` command initializes a new policy, or resumes the user's own checkpoint with `--resume`. The inference files contain Actor/Critic parameters and the time-selection arrays.
