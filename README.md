# A Bi-Level Neural-guided Path Integral Framework for Real-Time Full-Horizon Signal Temporal Logic Tasks robot manipulator

Franka robot manipulator experiments for a bi-level neural-guided path-integral framework with signal temporal logic (STL). Run four pretrained tasks and their ablations, or edit a scene template and train a new policy from scratch.

Supplementary robot-manipulator experiments for the [main project](https://github.com/luoyushuang11/A-Bi-Level-Neural-guided-Path-Integral-Framework-for-Real-Time-Full-Horizon-Signal-Temporal-Logic).

Simulation uses **MuJoCo 3.3.7** with the Franka Emika Panda robot model. The Python environment uses **Python 3.10**, **JAX/JAXlib 0.6.2** with CUDA 12 support, **Flax 0.10.7**, and **Optax 0.2.6**. Robot dynamics and contact simulation run in native MuJoCo; policy, MPPI and PPO computations use JAX on the GPU.

## Installation

Requires Linux x86_64, an NVIDIA driver compatible with CUDA 12, and GCC/OpenMP. Environment settings, pinned dependencies and system packages are listed in [environment.yml](environment.yml) and [requirements.txt](requirements.txt). Run from the repository root:

```bash
conda env create -f environment.yml
conda activate franka_stl_sim
python run.py check
```

The native C bridge builds automatically; simulation startup includes JAX compilation.

## Run a pretrained scene

```bash
python run.py run --scene reach_avoid --method 11 --device cuda --viewer
```

Omit `--viewer` for headless execution. The viewer displays a newly computed simulation. Replace `reach_avoid` with any identifier in the table below. All four models and robot assets are included; no separate model download is needed.

| Scene identifier | Task |
|---|---|
| `reach_avoid` | Reach and avoid obstacles |
| `reach_avoid_pick_place` | Reach and avoid with pick and place |
| `maze` | Traverse a maze |
| `maze_pick_place` | Traverse a maze with pick and place |

Methods: **11** = complete framework; **10** = high level only; **01** = MPPI only. Methods 11 and 10 load the included final models; 01 requires no trained model.

## Evaluate all three methods

```bash
python run.py evaluate --scene reach_avoid --methods 11 10 01 --trials 20 --device cuda --output runs/reach_avoid
```

Replace the scene identifier to evaluate another task. Each method uses the same 20 initial cases. Results include per-trial success and STL robustness, CSV/JSON records, and a summary figure. Add `--save-traces` to save trajectories. Use a new output directory for each evaluation.

To watch one full trial of each method in a graphical window:

```bash
python run.py evaluate --scene reach_avoid --methods 11 10 01 --trials 1 --device cuda --viewer --output runs/reach_avoid_view
```

The three methods run sequentially. Use `--trials 20 --viewer` to display the full evaluation; closing a window stops the evaluation. A working desktop/OpenGL session is required. On a server without a desktop, omit `--viewer`.

## Train a custom scene

```bash
python run.py make-scene --template reach_avoid --output my_scene.json
# Edit the geometry and supported task settings in my_scene.json.
python run.py train --scene reach_avoid --config my_scene.json --updates 100 --device cuda --output runs/my_training
python run.py run --scene reach_avoid --config my_scene.json --model runs/my_training/policy.msgpack --method 11 --device cuda --viewer
```

Training starts from random initialization. Add `--resume` to the training command to continue your own saved run. The update count is a training budget, not a convergence guarantee. Templates retain their supported task roles and STL structure; see the [training guide](docs/training.md) before changing them.

Code is organized by task under `src/simulation_franka/`; scene configurations and parameters are in `configs/` and `models/`. See [code layout](docs/implementation.md), [task definitions](docs/tasks.md), and [pretrained models](docs/models.md).

Panda robot XML and mesh assets are from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) and retain their upstream [Apache-2.0 licence](src/simulation_franka/assets/panda/LICENSE).
