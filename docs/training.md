# Custom-scene training

## Random initialization

```bash
python run.py make-scene --template starter --output my_scene.json
python run.py train --scene reach_avoid --config my_scene.json --updates 10 --device cuda --output runs/custom
python run.py train --scene reach_avoid --config my_scene.json --updates 10 --device cuda --output runs/custom --resume
python run.py run --scene reach_avoid --config my_scene.json --model runs/custom/policy.msgpack --method 10 --device cuda --viewer
```

The startup example uses a short task and a broad first-goal lesson to exercise the collection/update pipeline. No pretrained policy or evaluation trajectory is used as a training target. It is not a converged-policy example. More complex geometry and manipulation can require substantial training and curriculum design.

`checkpoint.msgpack` saves the user's complete resumable state. `policy.msgpack` is the lightweight inference export accepted by `run` and `evaluate`. CSV/JSONL logs retain actual rewards, update types, course labels, losses and robustness. Actor-frozen Critic calibration is distinct from PPO. Outputs are placed only in the directory explicitly provided by the user; keep long training runs on a disk with sufficient space.

Use `--batch-size` to change the number of collected episodes. Motion templates expose `--critic-warmup` for their initial Actor-frozen value calibration; zero is useful for a one-update PPO pipeline check. The default comes from the actual trainer. `--updates` is a finite budget, not a promise of task completion. A resumed run requires the same resolved training configuration/source.

## Supported templates

Copy `reach_avoid`, `reach_avoid_pick_place`, `maze` or `maze_pick_place` with `make-scene`. Geometry, object/goal positions and supported curriculum options can then be edited. The task roles are respectively A/B/C/D/E, A/B/C/E, A/P/B and A/B/P/C/E. Those role widths are part of the observation and predicate interfaces; arbitrary goal counts are rejected.

The STL implementation covers the bounded F/G/strong-Until conjunction fragment implemented by the task family. This is not an arbitrary nested-STL compiler. Manipulation templates have explicit held, support, release, posture and velocity predicates. The maze hold features currently assume the template time grid and formula; its geometry can change, while changing that schedule requires an explicit feature adaptation and validation. Keep the template's task `id`; use `title` as the display name.

The reach/avoid template has one safety G and five F/Until events in A/B/C/D/E order. The other families retain the predicate and event-role structure of their templates. Additional clauses or new role widths need an explicit observation/reward adaptation rather than silently accepting a structurally incompatible JSON. When changing a permitted time window, update any dependent offline lesson intervals as well.

Curriculum entries define training lessons. Passing a lesson is not success on the final task: evaluate the resulting policy using the complete scene, STL formula, physical contact conditions and full horizon. The public training templates do not require external model or state archives.

## Reward and low level

The high level uses one Gaussian Actor and one Critic. Ordinary clipped PPO is trained using five recorded reward components:

```text
r = scale * (-w_distance * D + w_invariance * N_violations
             + w_progress * progress_increment
             + w_success * I_complete_and_safe
             + w_terminal * I_terminal * clip(rho, -100, 100))
```

`w_invariance` is already negative in the configuration. `D` is the active task distance: TCP distance in motion tasks; approach/gripper/lift, carried-object pose, placement/release and final TCP distance in manipulation. The task-specific definitions are in `reach_avoid/training.py`, `maze/training.py`, `manipulation_training.py`, and the manipulation-maze adapter. Actual coefficients and curriculum options are in the copied JSON. Grasp and place are components of one policy/reward, not separate scripted controllers.

MPPI is not PPO-trained. It uses the frozen temporal penalty, predictor, Gaussian search and weighted update. For any newly trained policy, the same three methods can be tested using `evaluate --config my_scene.json --model runs/custom/policy.msgpack`; 01 independently removes the learned high level. Custom initial states are generated from the custom home pose using the custom configuration.
