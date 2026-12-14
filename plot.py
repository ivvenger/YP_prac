import csv
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np


runs = ["baseline", "max_iters_500", "box_target_strong", "qpos_strong", "gripper_off"]
colors = dict(zip(runs, ["#2059A5", "#D27624", "#008075", "#8048A5", "#BD4759"]))
history = defaultdict(list)
gaps = defaultdict(list)
with open("results/training.csv") as f:
    for row in csv.DictReader(f):
        history[row["experiment"]].append((int(row["iteration"]), float(row["mean_reward"])))
with open("results/episodes.csv") as f:
    for row in csv.DictReader(f):
        gaps[row["experiment"]].append(float(row["min_gripper_distance_m"]) * 100)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
panels = [
    ("Число итераций", [runs[0], runs[1]]),
    ("Приближение захвата и доставка куба", [runs[0], runs[2], runs[4]]),
    ("Награда за исходную позу", [runs[0], runs[3]]),
]
for ax, (title, names) in zip(axes.flat, panels):
    for name in names:
        x, y = np.array(history[name]).T
        avg = np.convolve(y, np.ones(25) / 25, mode="valid")
        ax.plot(x, y, color=colors[name], alpha=0.20, lw=0.8)
        style = "--" if name == "max_iters_500" else "-"
        ax.plot(x[24:], avg, style, color=colors[name], label=name, lw=2)
    ax.set(xlabel="Итерация", ylabel="Средняя награда", xlim=(0, 1000), ylim=(0, None))
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False, loc="center right" if len(names) == 3 else "lower right")

ax = axes[1, 1]
for n, name in enumerate(runs):
    values = np.array(gaps[name])
    ax.scatter(values, n + np.linspace(-0.15, 0.15, len(values)), color=colors[name], s=21)
ax.axvline(1.2, color="#555555", lw=1.2, ls="--", label="Порог 1,2 см")
ax.set_yticks(range(len(runs)), runs)
ax.set(xlabel="Минимальное расстояние от захвата до куба, см", xlim=(0, None), ylim=(5, -0.5))
ax.set_title("Насколько близко подошёл захват", loc="left", fontweight="bold")
ax.grid(axis="x", alpha=0.22)
ax.legend(frameon=False, loc="lower right")
fig.savefig("results/comparison.png", dpi=160)
