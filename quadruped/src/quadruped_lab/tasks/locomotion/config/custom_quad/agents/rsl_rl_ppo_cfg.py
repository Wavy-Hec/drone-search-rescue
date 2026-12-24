# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2026 Hector Lugo
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""rsl-rl PPO settings of the custom quadruped's tasks.

The rough network, 235 -> 512 -> 256 -> 128 -> 12, is the one in ``checkpoints_2x/height_scanner_model_rslrl5.pt``.
"""

from isaaclab.utils import configclass, replace
from isaaclab_rl.rsl_rl import RslRlCNNModelCfg, RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

ROUGH_PPO_ALGORITHM_CFG = RslRlPpoAlgorithmCfg(
    value_loss_coef=0.5,
    use_clipped_value_loss=True,
    clip_param=0.2,
    entropy_coef=0.0025,
    num_learning_epochs=5,
    num_mini_batches=4,
    learning_rate=1.0e-3,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=1.0,
)

# More exploration for harder terrain. Both values are Isaac Lab's: velocity tasks and the ANYmal-D rough runner.
RUBBLE_PPO_ALGORITHM_CFG = replace(ROUGH_PPO_ALGORITHM_CFG, value_loss_coef=1.0, entropy_coef=0.005)

# Isaac Lab's values for camera policies. With the adaptive learning rate the image features change faster than the
# rest of the network can follow, and training does not converge.
DEPTH_PPO_ALGORITHM_CFG = replace(ROUGH_PPO_ALGORITHM_CFG, schedule="fixed", learning_rate=7.0e-5, num_mini_batches=8)


@configclass
class CustomQuadRoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Rough task: two plain networks on the policy observations."""

    num_steps_per_env = 24
    max_iterations = 80000
    save_interval = 50
    experiment_name = "custom_quad_rough"
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False)
    algorithm = ROUGH_PPO_ALGORITHM_CFG


@configclass
class CustomQuadFlatPPORunnerCfg(CustomQuadRoughPPORunnerCfg):
    """Flat task: the rough settings."""

    experiment_name = "custom_quad_flat"


@configclass
class CustomQuadRubblePPORunnerCfg(CustomQuadRoughPPORunnerCfg):
    """Rubble task: starts from a checkpoint of the rough network (``--checkpoint``) and counts its iterations on."""

    max_iterations = 2000
    save_interval = 100
    experiment_name = "custom_quad_rubble"
    algorithm = RUBBLE_PPO_ALGORITHM_CFG


@configclass
class CustomQuadRoughDepthPPORunnerCfg(CustomQuadRoughPPORunnerCfg):
    """Depth task: the actor sees the depth image through a CNN, the critic the height scan instead."""

    experiment_name = "custom_quad_rough_depth"
    obs_groups = {"actor": ["policy", "depth"], "critic": ["policy", "privileged"]}
    actor = RslRlCNNModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=1.0),
        # (1, 48, 64) -> (16, 22, 30) -> (32, 10, 14) -> (32, 4, 6): 768 features
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32],
            kernel_size=[5, 3, 3],
            stride=[2, 2, 2],
            activation="elu",
        ),
    )
    algorithm = DEPTH_PPO_ALGORITHM_CFG
