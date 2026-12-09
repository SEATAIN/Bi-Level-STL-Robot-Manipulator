# Code layout

`run.py` exposes scene execution, evaluation and custom-scene training through `src/franka_sim/`.

| Directory | Contents |
|---|---|
| `src/simulation_franka/reach_avoid/` | Reach/avoid scene, STL prediction, neural planning, MPPI and PPO training |
| `src/simulation_franka/maze/` | Maze scene, hold-task logic, controller and training |
| `src/simulation_franka/maze_pick_place/` | Maze manipulation predicates, controller integration and training |
| `src/simulation_franka/manipulation_common/` | Shared manipulation task and training components |
| `src/simulation_franka/` | Shared kinematics, collision checks, STL, PPO, manipulation dynamics and native feedback |
| `configs/` | Four final scene/task configurations and paired evaluation cases |
| `models/` | Four pretrained inference models |
| `examples/` | Editable training templates |

Plain pick-and-place tasks use the shared `manipulation*.py` modules. The `_maze_pick_place/` directory supplies task-specific collision, contact and feedback implementations for maze manipulation. Scene selection occurs before numerical imports; use a separate process for each scene.

The native feedback C bridge builds in the system temporary directory. JAX performs policy, MPPI and PPO computations on CUDA; native MuJoCo advances the physical state. Task horizons, collision margins, full STL evaluation and method-specific solver settings are defined in the scene configurations.

Both `run --viewer` and `evaluate --viewer` display the currently computed simulation. Rendering does not change the commands or the task acceptance criteria. Short `run --steps` checks are explicitly incomplete and never count as successful full-task trials.
