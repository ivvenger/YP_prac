import argparse
import json
import random
import time
from pathlib import Path

import jax
import numpy as np
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from settings import ENV_NAME, build_runner_cfg, set_reward


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_name", required=True)
    parser.add_argument("--max_iters", type=int, default=1001)
    parser.add_argument("--num_envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    jax.config.update("jax_default_matmul_precision", "highest")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    folder = Path("logs") / args.exp_name
    folder.mkdir(parents=True, exist_ok=True)
    env_cfg = registry.get_default_config(ENV_NAME)
    set_reward(env_cfg, args.exp_name)
    raw_env = registry.load(ENV_NAME, config=env_cfg)
    env = wrapper_torch.RSLRLBraxWrapper(
        raw_env, num_actors=args.num_envs, seed=args.seed,
        episode_length=env_cfg.episode_length, action_repeat=1, device_rank=None
    )
    env.device = torch.device("cpu")
    env.cfg = {}
    cfg = build_runner_cfg()
    cfg.update(seed=args.seed, max_iterations=args.max_iters, save_interval=50)
    params = dict(vars(args), scales=env_cfg.reward_config.scales.to_dict(), runner=cfg)
    (folder / "config.json").write_text(json.dumps(params, indent=2))
    runner = OnPolicyRunner(env, cfg, str(folder), device="cpu")
    start = time.perf_counter()
    runner.learn(num_learning_iterations=args.max_iters, init_at_random_ep_len=False)
    elapsed = time.perf_counter() - start
    (folder / "seconds.txt").write_text(f"{elapsed:.3f}\n")
    print(f"Обучение завершено за {elapsed:.0f} с ({elapsed / 60:.1f} мин)")


if __name__ == "__main__":
    main()
