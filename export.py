import csv
import json
from pathlib import Path

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


RUNS = ["baseline", "max_iters_500", "box_target_strong", "qpos_strong", "gripper_off"]


def export(name):
    folder = Path("logs") / name
    config = json.loads((folder / "config.json").read_text())
    seconds = float((folder / "seconds.txt").read_text())
    last = config["max_iters"] - 1
    log = EventAccumulator(str(folder), size_guidance={"scalars": 0}).Reload()
    rewards = log.Scalars("Train/mean_reward")
    if rewards[-1].step != last:
        raise ValueError(f"{name} завершился на итерации {rewards[-1].step}")
    path = folder / f"model_{last}.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    weights = {k: v.numpy() for k, v in checkpoint["actor_state_dict"].items()}
    np.savez_compressed(f"models/{name}.npz", **weights)
    return rewards, seconds


def main():
    Path("models").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    with open("results/training.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["experiment", "iteration", "mean_reward", "total_seconds"])
        for name in RUNS:
            rewards, seconds = export(name)
            for point in rewards:
                duration = seconds if point.step == rewards[-1].step else ""
                writer.writerow([name, point.step, point.value, duration])
            print(f"{name}  {rewards[-1].value:.2f}  {seconds:.1f} с")


if __name__ == "__main__":
    main()
