"""PPO settings of the trajectory-tracking task."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class TrackTrajectoryPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Like Isaac Lab's tracking task for this drone, except for the values with a comment."""

    num_steps_per_env = 24
    max_iterations = 2000  # there 1500
    save_interval = 100  # there 50
    experiment_name = "drone_lab_track_trajectory"
    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,  # there False, but these inputs mix metres, metres per second and quaternions
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,  # there 0.001
        num_learning_epochs=4,
        num_mini_batches=4,
        learning_rate=4.0e-4,
        schedule="adaptive",
        gamma=0.98,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
