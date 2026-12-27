"""Headless closed loop of judo: the simulation waits for every plan, so the result does not depend on the CPU.

The task, optimizer, controller and simulation classes are judo's own, with the repository defaults. This file only
replaces the asynchronous dora nodes and saves the states; docker/evaluate.py judges them.
"""

import argparse
import time
from pathlib import Path

import numpy as np

from judo.controller import make_controller
from judo.simulation import get_simulation_backend
from judo.tasks import get_task_registration


def run(task: str, optimizer: str, seed: int, seconds: float, steps_per_plan: int, out: Path) -> None:
    """Simulate one episode and save its states."""
    np.random.seed(seed)
    controller = None if optimizer == "hold" else make_controller(task, optimizer)
    np.random.seed(seed)  # same initial state for every optimizer
    sim = get_simulation_backend(get_task_registration(task).simulation_backend)(init_task=task)
    sim_task = sim.task
    hold = np.asarray(getattr(sim_task, "reset_command", sim_task.optimizer_warm_start()), dtype=float)
    if hold.shape != (sim_task.nu,):
        hold = sim_task.optimizer_warm_start()

    sim_dt = sim_task.sim_model.opt.timestep * sim_task.physics_substeps
    if steps_per_plan == 0 and controller is not None:
        steps_per_plan = max(1, round(1.0 / controller.controller_cfg.control_freq / sim_dt))
    log: dict[str, list] = {k: [] for k in ("time", "qpos", "goal_quat", "success", "plan_time")}
    for step in range(round(seconds / sim_dt)):
        if controller is not None and step % steps_per_plan == 0:
            controller.update_states(sim.sim_state)
            start = time.perf_counter()
            controller.update_action()
            log["plan_time"].append(time.perf_counter() - start)
        command = hold if controller is None else controller.action(sim_task.data.time)
        sim.step(command)
        log["time"].append((step + 1) * sim_dt)
        log["qpos"].append(sim_task.data.qpos.copy())
        log["goal_quat"].append(np.array(getattr(sim_task, "goal_quat", np.zeros(4))))
        log["success"].append(sim_task.success(sim_task.sim_model, sim_task.data))
    tag = f"{task}-{optimizer}-{seed}-{seconds:g}s-every{steps_per_plan}"
    np.savez_compressed(out / f"{tag}.npz", **{k: np.array(v) for k, v in log.items()})


def main() -> None:
    """Command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("task")
    parser.add_argument("--optimizers", nargs="+", default=["cem"], help="cem, mppi, ps, or hold (no planning)")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--steps-per-plan", type=int, default=0, help="0: one plan per control period")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for optimizer in args.optimizers:
        for seed in range(args.seeds):
            run(args.task, optimizer, seed, args.seconds, args.steps_per_plan, args.out)
            print(f"[closed_loop] {args.task} {optimizer} seed {seed} done", flush=True)


if __name__ == "__main__":
    main()
