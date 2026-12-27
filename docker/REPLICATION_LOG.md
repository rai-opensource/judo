---
venue: ICRA
year: 2026
repo: bdaiinstitute__judo
url: https://github.com/bdaiinstitute/judo
commit: "96d6f45"
paper: "Judo: A User-Friendly Open-Source Package for Sampling-Based Model Predictive Control"
languages: Python, C++
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/closed_loop.py, docker/evaluate.py, docker/plan_time.py, docker/run_demo.sh, docker/run_tests.sh, docker/run_benchmark.sh
base_image: "ghcr.io/prefix-dev/pixi:0.63.2-noble"
gpu_required: "no"
data: "downloaded automatically during the build: meshes from the judo GitHub release, Spot model from mujoco_menagerie"
demo: "headless closed loop of cartpole, cylinder push and LEAP cube rotation with CEM, against no control, judged from the saved states"
run_command: "docker build -t osrr/bdaiinstitute__judo:demo . && docker run --rm --init osrr/bdaiinstitute__judo:demo"
result: partial
result_detail: "91 tests passed; cartpole 29/30, cylinder push 30/30, LEAP cube 4-7 goals in 30 s in 9/9 runs, Spot tire 3/3, FR3 pick 2/2 (undecided, 5 planned), no-control baselines 0; Table II: task order and optimizer spread agree, but leap/cartpole time ratio 46 (paper 12-13); the shipped benchmark never switches task"
fixes: "make added to the image (missing in the pixi environment); C++ module built with two jobs; own synchronous headless runner instead of the GUI; benchmark ended by a script, and its task switch repaired inside the container for a second run"
image_size: 4.4 GB
build_minutes: 4
work_minutes: 166
date: "2026-12-27"
---

## Summary

judo is a Python package for sampling-based MPC on MuJoCo: three optimizers (CEM, MPPI, PS), a set of tasks and a browser
GUI. It installs from its lock file and works: all CPU tests pass, the GUI answers, and with the default settings the
controllers solve the tasks we ran, while the same tasks without control are never solved.

The paper's only numbers are planning times (Table II). We reproduce the order of the tasks and the small difference between
optimizers, but not the ratio between tasks, and the shipped `benchmark` command cannot produce such a table:
it measures the initial task every time. Two points of our criterion fail and one is undecided, so the result is **partial**.
(Later: the FR3 trials were completed, and the time ratio was traced mainly to our own CPU limit; see the last section.)

## Repository

Version 0.1.0 (May 2026). The paper we could read is arXiv v1 (June 2025), from the time of release 0.0.1; we did not see the ICRA
version. Since then: Spot tasks, a GPU rollout backend, MuJoCo 3.6, and a friction of 0.01 instead of 0 in cylinder_push. The default
number of rollouts for the paper's three tasks is unchanged (32, one thread each).

## Steps

1. The criterion was written before the build. Thresholds for the closed loop are ours, since the paper gives no success numbers.
2. Build: `pixi run build` needs `make`, which the pixi environment does not contain; added with apt.
3. Closed loop: `docker/closed_loop.py` uses the authors' task, optimizer, controller and simulation classes, but the simulation waits for
   each plan. The controller replans at its default 20 Hz of simulated time. **The results therefore do not show real-time operation.**
4. Changes for lack of time, noted before seeing success data: FR3 stops when its rule is decided, one seed for the extra LEAP run,
   and no closed loop for leap_cube_down and caltech_leap_cube. LEAP PS seed 2 and the LEAP baseline were run later, because the
   first LEAP container reached its 40 min limit. FR3 reached its 55 min limit after two of the planned episodes.

## Result

| Point | Criterion | Observed | |
| --- | --- | --- | --- |
| A tests | no failure | 91 passed, 1 module skipped (needs CUDA) | met |
| B1 | cartpole < cylinder_push < leap_cube | yes, all optimizers | met |
| B2 | leap/cartpole time ratio 6 to 25 (paper 11.6 and 13.3) | 45.9 | **not met** |
| B3 | slowest/fastest optimizer <= 1.5 | 1.16, 1.39, 1.25 | met |
| B4 | cartpole, cylinder_push below 50 ms | 1.2-1.3 ms, 2.1-2.9 ms | met |
| C | shipped `benchmark`: leap/cartpole >= 3 | about 1 (all near 6 ms) | **not met** |
| D1 cartpole | upright and centred, 10 seeds, >= 80 % | CEM 10, MPPI 9, PS 10 of 10; baseline 0 | met |
| D2 cylinder_push | within 0.3 m, 10 seeds, >= 80 % | 10 of 10 each, at most 0.021 m; baseline 0 | met |
| D3 leap_cube | mean >= 2 goals in 30 s, 3 seeds | CEM 6.7, MPPI 5.3, PS 5.0; no drops; baseline 0 | met |
| D4 fr3_pick | >= 60 % of 5 seeds | 2 of 2 run (errors 0.010 and 0.050 m, limit 0.05); baseline 0 of 5 | **undecided** |
| D5 spot_tire_upright | >= 2 of 3 | 3 of 3, upright after 5.8 to 7.0 s; baseline 0 | met |
| E GUI | HTTP 200 | yes, after 7 s | met |

Planning time in ms, mean (CEM / MPPI / PS). Ours: i7-7700T, container limited to 4 CPUs, shared machine (load 9 to 16):

| Task | Paper ThinkPad, 10 threads | Paper Threadripper, 10 threads | Ours, 10 rollouts | Ours, default 32 | Ours, `benchmark` repaired |
| --- | --- | --- | --- | --- | --- |
| cartpole | 4.4 / 4.4 / 4.3 | 1.3 / 1.5 / 1.3 | 1.3 / 1.3 / 1.2 | 3.1 / 2.9 / 2.8 | 17 / 6 / 6 |
| cylinder_push | 5.3 / 7.1 / 6.7 | 2.1 / 2.5 / 2.0 | 2.9 / 2.3 / 2.1 | 8.0 / 6.4 / 5.2 | 17 / 18 / 15 |
| leap_cube | 48.8 / 51.7 / 51.2 | 19.8 / 17.7 / 16.8 | 51 / 63 / 58 | 205 / 240 / 210 | 766 / 800 / 642 |

- **Real time:** cartpole and cylinder_push fit easily in the 50 ms control period here. leap_cube with the defaults does not
  (0.2 s alone, 0.6 to 0.8 s in the full application). The paper's laptop is itself at the 50 ms limit.
- **The ratio** is higher because leap_cube is slow here while cartpole is as fast as on the authors' workstation. We did not find the cause at this point (see the last section). With
  10 threads on 4 CPUs, long rollouts may suffer more; the paper does not state the number of rollouts, and versions differ.
- **`benchmark` defect:** `BenchmarkerNode.cycle_task_optimizer_pair` assigns `self.active_pair` and then compares the new names with it, so the
  messages that change task and optimizer are never sent. All 33 rows measure the initial pair (cylinder_push, CEM): 6 to 8 ms, except four rows at 12 to 17 ms. Release 0.0.1 has the same
  lines. (Corrected later: started once per pair, the command measures that pair correctly; see the last section.)
  With the comparison removed (in the container only), the tables differ by task as in the last column.
- With the switch repaired and all tasks, a process was killed at fr3_pick/MPPI in a 6 GB container (memory suspected, not
  confirmed); the last column comes from a second run with the paper's three tasks.
- **LEAP speed in the GUI (from the code; measured in the last section):** the planner model uses 0.01 s steps and the simulation model 0.002 s,
  and the simulation node sleeps 0.01 s per step. The LEAP tasks would then run at one fifth of real time at best. Replanning
  at that ratio (every 5 steps) also works: 2 goals in 10 s, one seed, the same as at 20 Hz.

```
[summary] cartpole cem 10s every1: 3/3
[summary] cylinder_push cem 30s every2: 3/3
[summary] leap_cube cem 10s every25: 1/1
[summary] leap_cube hold 10s every0: 0/1
[demo] RESULT: PASS (7/7 planned episodes solved)
```

The demo's PASS covers these seven episodes only, not the whole criterion.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/bdaiinstitute__judo.git
cd bdaiinstitute__judo
docker build -t osrr/bdaiinstitute__judo:demo .
docker run --rm --init osrr/bdaiinstitute__judo:demo                                   # demo, about 2 min
docker run --rm --init osrr/bdaiinstitute__judo:demo docker/run_tests.sh
docker run --rm --init osrr/bdaiinstitute__judo:demo python docker/plan_time.py
docker run --rm --init osrr/bdaiinstitute__judo:demo docker/run_benchmark.sh           # add "switch" for the repaired run
docker run --rm --init -v <results>:/out osrr/bdaiinstitute__judo:demo bash -c \
  "python docker/closed_loop.py leap_cube --optimizers cem mppi ps hold --seeds 3 --seconds 30 --out /out && python docker/evaluate.py /out"
docker run --rm --init -p 127.0.0.1:8080:8080 osrr/bdaiinstitute__judo:demo judo       # GUI
```

`<results>` must be writable by user 1001.

## Limitations / notes

- Not tested: `run_mpc` and its tests (CUDA), asynchronous closed-loop success, GUI interaction, the other Spot tasks in closed loop.
- FR3 needs 1.5 to 2.2 s per plan on 2 CPUs (64 rollouts of 250 steps).
- The times come from a shared, loaded machine and must not be read as a speed comparison with the paper.
- The Spot policy is the authors' released ONNX network, used for inference only.

## Reviewer note (2026-12-27)

Successes were recomputed from the saved states with a separate script: cartpole 10/9/10, cylinder_push final distance at most 0.021 m, the same LEAP
goal counts, Spot 3/3, all baselines 0. The time ratio of 46 and the `benchmark` defect (`active_pair` set before the comparison) are confirmed. FR3 seed 1 ended at
0.0498 m, just inside the 0.05 m limit.

## Test of this branch

2026-12-27, on another computer (i7-11700KF, 8 cores / 16 threads, shared with other jobs, load 3 to 54), CPU only, every container
with `--cpus=3 --memory=24g`. `main` was still at 96d6f45. The image was built from a fresh clone of this branch.

- **Demo:** PASS, 7 of 7 planned episodes; the 7 episodes without planning (`hold`) print FAIL, as expected.
- **Upstream tests:** 91 passed, 1 module skipped (needs CUDA). **GUI:** HTTP 200 after 5 s.
- **FR3 pick, the 5 planned trials with the criterion unchanged:** 4 of 5, so point D4 (>= 60 %) is **met**. Distances 0.010, 0.050
  (0.0498), 0.021 and 0.026 m; seed 3 failed, with the cube at 0.676 m. Seeds 0 and 1 gave the same distances as on the first computer.
  The log above does not give the episode length; we used 30 s (CEM). In seeds 0, 1 and 2 the cube did not move after 15 s.
- **Time ratio leap_cube/cartpole (point B2):** `docker/plan_time.py` now prints how often the container was stopped by its CPU limit, and
  can leave idle time after each plan. One rollout uses one thread, so 10 planning threads are 10 rollouts.

  | Setting (50 plans per pair) | cartpole, ms | cylinder_push, ms | leap_cube, ms | leap/cartpole | throttled periods, leap_cube |
  | --- | --- | --- | --- | --- | --- |
  | 10 threads, no pause | 0.66 / 0.55 / 0.50 | 0.82 / 0.79 / 0.78 | 30 / 41 / 39 | 64 | 17 / 22 / 21 |
  | 32 threads (default), no pause | 1.3 / 1.2 / 1.2 | 2.5 / 2.6 / 1.8 | 151 / 137 / 166 | 124 | 78 / 70 / 85 |
  | 10 threads, 0.4 s pause | 1.8 / 2.0 / 1.7 | 3.0 / 2.9 / 2.3 | 27 / 39 / 34 | 19 | 0 |
  | 10 threads, 0.4 s pause, 4 cores | 2.4 / 2.5 / 2.4 | 4.1 / 4.3 / 3.4 | 45 / 51 / 56 | 21 | 0 |
  | 4 threads, 0.4 s pause | 2.1 / 1.8 / 1.8 | 2.2 / 2.1 / 2.0 | 18 / 20 / 18 | 10 | 0 |
  | 32 threads, 0.4 s pause | 3.6 / 3.2 / 3.5 | 5.5 / 4.7 / 4.3 | 115 / 107 / 154 | 37 | 40 / 35 / 68 |

  With `--cpus`, the threads run on all cores until the allowance of the period (100 ms) is used, and then stop. This stops leap_cube but not
  cartpole. Without these stops the ratio is 10 to 21 (paper: 11 to 13), inside our original limits of 6 to 25. So the high ratio is mainly an
  effect of **our container limit**, not of judo. The pause also makes the short plans slower, and other jobs were running, so this is not
  a confirmation of Table II. The 46 of the first computer was not repeated there. The models and solver settings of cartpole and leap_cube are
  the same as in release 0.0.1; the effect of the MuJoCo version (3.3.2 then, 3.6 now) was not tested.
- **`benchmark`:** as shipped, all 33 rows are 5 to 8 ms (cylinder_push with CEM). Started with `task=leap_cube optimizer=ps`, all 33 rows are 125 to
  358 ms, and with `task=cartpole optimizer=ps` 2 to 5 ms: the command measures the pair it is started with. If the new names are compared with the previous
  pair (`docker/run_benchmark.sh switch`), the rows differ by task: 5 to 6, 6 to 7 and 199 to 231 ms. Open pull request #123 rewrites this part.
- **Speed of the simulation node:** the unchanged `SimulationNode.spin()`, without dora and with a constant command, simulated 1.56 s in 8 s for the three LEAP
  tasks (0.19 of real time), and 0.95 to 0.99 for cartpole, cylinder_push and fr3_pick. With
  `self.task.sim_model.opt.timestep * self.task.physics_substeps` in `Simulation.timestep` the LEAP tasks reach 0.92. Releases 0.0.1 to 0.0.6 used the time step of `sim_model`; #110 changed it.
- **`make`:** without it on the system, `pixi run build` stops ("unable to find a build program corresponding to Unix Makefiles"). After `pixi add make` it builds.
- `pip install judo-rai` in `python:3.12-slim` installs 0.1.0 and imports (nothing more was tested).
- The upstream tests also pass (91) with the changes of `benchmark` and `Simulation.timestep` together.
- Changes to our files after the first replication: `plan_time.py` (above), `evaluate.py` prints the criteria, `run_benchmark.sh` accepts overrides,
  `.dockerignore`, and the formatting of the upstream pre-commit hooks (without their copyright line).
