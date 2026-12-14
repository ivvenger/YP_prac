import argparse
import csv
from pathlib import Path

import jax
import numpy as np
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.models.mlp_model import MLPModel

from settings import ENV_NAME, build_runner_cfg


def load_policy(env, path):
    cfg = build_runner_cfg()
    params = cfg["actor"]
    params.pop("class_name")
    obs = {"state": torch.zeros(1, env.observation_size)}
    model = MLPModel(obs, cfg["obs_groups"], "actor", env.action_size, **params)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            weights = {k: torch.from_numpy(data[k]) for k in data.files}
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        weights = checkpoint["actor_state_dict"]
    model.load_state_dict(weights)
    return model.eval()


@torch.no_grad()
def episode(model, env, reset, step, seed, length):
    state = reset(jax.random.PRNGKey(seed))
    target = np.array(state.info["target_pos"])
    start = np.array(state.data.qpos)
    peak_z = float(start[11])
    min_gap = np.inf
    max_motion = 0.0
    for i in range(length):
        obs = wrapper_torch._jax_to_torch(state.obs)
        action = model({"state": obs}).clamp(-1, 1)
        state = step(state, wrapper_torch._torch_to_jax(action.flatten()))
        q = np.array(state.data.qpos)
        peak_z = max(peak_z, float(q[11]))
        box = np.array(state.data.xpos)[env._obj_body]
        grip = np.array(state.data.site_xpos)[env._gripper_site]
        gap = np.linalg.norm(box - grip)
        min_gap = min(min_gap, float(gap))
        max_motion = max(max_motion, float(np.linalg.norm(q[:7] - start[:7])))
        if state.done:
            break

    distance = np.linalg.norm(q[9:12].astype(float) - target)
    return {
        "seed": seed, "steps": i + 1,
        "success": int(distance < 0.05), "grasp": int(peak_z > 0.20),
        "final_distance_m": round(float(distance), 6),
        "max_cube_z_m": round(peak_z, 6),
        "cube_shift_xy_m": round(float(np.linalg.norm(q[9:11] - start[9:11])), 6),
        "min_gripper_distance_m": round(min_gap, 6),
        "max_joint_displacement_rad": round(max_motion, 6),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("results/episodes.csv"))
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    jax.config.update("jax_default_matmul_precision", "highest")
    torch.set_num_threads(1)
    cfg = registry.get_default_config(ENV_NAME)
    env = registry.load(ENV_NAME, config=cfg)
    reset = jax.jit(env.reset)
    step = jax.jit(env.step)
    rows = []
    for path in args.checkpoint:
        name = path.stem if path.suffix == ".npz" else path.parent.name
        model = load_policy(env, path)
        results = []
        for seed in range(args.seed, args.seed + args.episodes):
            row = episode(model, env, reset, step, seed, cfg.episode_length)
            results.append(row)
            rows.append({"experiment": name, **row})
        successes = sum(r["success"] for r in results)
        grasps = sum(r["grasp"] for r in results)
        print(f"{name}  SR {successes}/{args.episodes}  Захваты {grasps}/{args.episodes}")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
