# train_ppo.py
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from building_env import MultiZoneBuildingEnv

if __name__ == "__main__":

    # Create vectorized environments (SB3 handles Gymnasium compatibility)
    env = MultiZoneBuildingEnv(
    n_zones=4,
    episode_length_steps=96,
    T_set=24.0,
    comfort_tolerance=1.0,
    )


    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=5e-4,
        batch_size=256,
        n_steps=1024,
        gamma=0.99,
    )

    model.learn(total_timesteps=200000)


    model.save("ppo_multizone_building")
    print("Training complete!")
