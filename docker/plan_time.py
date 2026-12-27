"""Control update time per task and optimizer (Table II of the paper), measured around Controller.update_action().

One rollout uses one thread, as in judo. A container started with `--cpus=N` is not given N cores: its threads run on
all cores until N x 100 ms of processor time are used within 100 ms, and are then stopped until the next period. A long
plan with many threads is stopped, a short one is not, which changes the ratio between tasks. The script therefore
prints how many periods were throttled, and `--pause` leaves idle time after each plan so that the limit is not reached.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
from closed_loop import get_simulation_backend, get_task_registration, make_controller

TASKS = ("cartpole", "cylinder_push", "leap_cube")
OPTIMIZERS = ("cem", "mppi", "ps")


def throttled() -> int:
    """Number of throttled scheduler periods of this container (cgroup v2), or -1 if unknown."""
    try:
        lines = Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines()
        return int(dict(line.split() for line in lines)["nr_throttled"])
    except (OSError, KeyError):
        return -1


def machine() -> str:
    """Processor, usable logical CPUs and CPU limit of the container."""
    info = Path("/proc/cpuinfo").read_text().splitlines()
    name = next((line.split(":")[1].strip() for line in info if line.startswith("model name")), "unknown")
    limit = Path("/sys/fs/cgroup/cpu.max")
    quota = limit.read_text().strip() if limit.exists() else "unknown"
    return f"{name}; usable logical CPUs {sorted(os.sched_getaffinity(0))}; cpu.max '{quota}'"


def sample(task: str, optimizer: str, rollouts: int, count: int, pause: float) -> tuple[list[float], int]:
    """Time `count` plans in closed loop, after 5 plans of warm-up; also return the throttled periods during plans."""
    np.random.seed(0)
    controller = make_controller(task, optimizer)
    if rollouts:
        controller.optimizer_cfg.num_rollouts = rollouts
    sim = get_simulation_backend(get_task_registration(task).simulation_backend)(init_task=task)
    steps = max(1, round(1 / controller.controller_cfg.control_freq / sim.task.sim_model.opt.timestep))
    times, stops = [], 0
    for k in range(count + 5):
        controller.update_states(sim.sim_state)
        before = throttled()
        start = time.perf_counter()
        controller.update_action()
        elapsed = time.perf_counter() - start
        if k >= 5:
            times.append(1e3 * elapsed)
            stops += throttled() - before
        for _ in range(steps):
            sim.step(controller.action(sim.task.data.time))
        time.sleep(pause)
    return times, stops


def main() -> None:
    """Two interleaved rounds, so that changes of the machine load touch every pair."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollouts", type=int, nargs="+", default=[10, 0], help="0: the repository default (32)")
    parser.add_argument("--pause", type=float, default=0.0, help="idle seconds after each plan")
    parser.add_argument("--samples", type=int, default=50, help="plans per round and pair")
    args = parser.parse_args()
    print(machine())
    for rollouts in args.rollouts:
        print(f"rollouts = threads = {rollouts or 'repository default'}; pause {args.pause} s; load {os.getloadavg()}")
        results: dict = {}
        stops: dict = {}
        for _ in range(2):
            for task in TASKS:
                for optimizer in OPTIMIZERS:
                    t, n = sample(task, optimizer, rollouts, args.samples, args.pause)
                    results.setdefault((task, optimizer), []).extend(t)
                    stops[(task, optimizer)] = stops.get((task, optimizer), 0) + n
        for (task, optimizer), t in results.items():
            print(
                f"{task:14s} {optimizer:5s} mean {np.mean(t):7.2f} +- {np.std(t):6.2f} ms, median {np.median(t):7.2f}, "
                f"throttled periods {stops[(task, optimizer)]} in {len(t)} plans"
            )
        means = {t: np.mean([np.mean(v) for k, v in results.items() if k[0] == t]) for t in TASKS}
        for task in ("cylinder_push", "leap_cube"):
            print(f"ratio {task}/cartpole {means[task] / means['cartpole']:.2f}")
        print(f"load at the end {os.getloadavg()}\n", flush=True)


if __name__ == "__main__":
    main()
