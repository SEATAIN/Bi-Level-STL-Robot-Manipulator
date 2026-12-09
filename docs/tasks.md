# Tasks and evaluation

The four scene identifiers select the following tasks.

| Identifier | Physical task |
|---|---|
| `reach_avoid` | Visit A, B, C, D and E around four grounded obstacles; obey three Until ordering constraints and full-horizon safety. |
| `reach_avoid_pick_place` | Pick up at A, carry through B, place/release/stabilize at C, then move the empty tool to E. |
| `maze` | Reach A, traverse to P, hold P during 22–24 seconds, reach B, and hold B during 36–40 seconds. |
| `maze_pick_place` | Pick up at A, reach B and internal P with the entry-route guard, place/release/stabilize at C, then reach E. |

The authoritative complete expressions are the `task_spec.clauses` in each `configs/*.json`. All operators use bounded closed intervals; the strong Until prefix includes its witness instant. A full-horizon trajectory succeeds iff the independently recomputed original formula has rho >= 0. Partial `--steps` runs have null success/rho and are never counted as completed trials.

11 and 10 use the same Actor, Critic and saved time Elite initialization. 11 adds the MPPI refinement; 10 directly executes the learned high-level action. 01 does not load a model and begins from its own cold-start sequence. Its fixed allocations, search budget and cost settings are defined in the ablation configurations, which need not equal 11's numerical budgets.

Coordinates are in metres: x forward from the arm base, y left and z up from the table. The usable table is x=0..1.20, y=-0.40..0.40. Box dimensions are represented as half sizes. Pick/place targets describe the payload centre where specified; they are not all TCP targets.

Default evaluation uses twenty explicit paired initial conditions per scene. All methods run the full horizon even when a clause has already failed. Optional trajectory export records measured states and predicates, not a planned path substituted for the physical plant. Success/robustness statistics include every requested trial; successful-only mean rho is separately named.
