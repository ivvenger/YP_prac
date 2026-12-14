from mujoco_playground.config import manipulation_params


ENV_NAME = "PandaPickCube"


def set_reward(env_cfg, name):
    if name == "box_target_strong":
        env_cfg.reward_config.scales.box_target = 40.0
    elif name == "qpos_strong":
        env_cfg.reward_config.scales.robot_target_qpos = 30.0
    elif name == "gripper_off":
        env_cfg.reward_config.scales.gripper_box = 0.0
    elif name not in ("baseline", "max_iters_500"):
        raise ValueError(name)


def build_runner_cfg():
    cfg = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()
    cfg.pop("policy", None)
    model = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": [512, 256, 128],
        "activation": "elu",
    }
    cfg["actor"] = dict(model, distribution_cfg={
        "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
        "init_std": 1.0,
    })
    cfg["critic"] = model
    cfg["obs_groups"] = {"actor": ["state"], "critic": ["state"]}
    return cfg
