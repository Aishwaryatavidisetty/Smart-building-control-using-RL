# visualize_results.py
import numpy as np
import matplotlib.pyplot as plt

from building_env import MultiZoneBuildingEnv
from controllers import RuleBasedController, PIDController
from stable_baselines3 import PPO


def rollout(env, policy, deterministic: bool = True):
    """
    Run a single episode and collect:
    temps (steps, zones), hvac_actions, light_actions, rewards, etc.
    env: Gymnasium Env
    policy: SB3 model OR callable(obs) -> action
    """
    obs, info = env.reset()
    terminated = False
    truncated = False

    temps = []
    hvac_actions = []
    light_actions = []
    rewards = []
    E_totals = []
    comfort_penalties = []

    while not (terminated or truncated):
        if hasattr(policy, "predict"):
            action, _ = policy.predict(obs, deterministic=deterministic)
        else:
            action = policy(obs)

        obs, reward, terminated, truncated, info = env.step(action)

        temps.append(info["T_indoor"].copy())
        hvac_actions.append(action[0::2].copy())
        light_actions.append(action[1::2].copy())
        rewards.append(reward)
        E_totals.append(info.get("E_total", 0.0))
        comfort_penalties.append(info.get("comfort_penalty", 0.0))

    temps = np.array(temps)
    hvac_actions = np.array(hvac_actions)
    light_actions = np.array(light_actions)
    rewards = np.array(rewards)
    E_totals = np.array(E_totals)
    comfort_penalties = np.array(comfort_penalties)

    return temps, hvac_actions, light_actions, rewards, E_totals, comfort_penalties


def plot_episode(env, policy, title: str):
    temps, hvac_actions, light_actions, rewards, E_totals, comfort_penalties = rollout(
        env, policy
    )
    steps = np.arange(len(temps))
    n_zones = temps.shape[1]

    fig, axs = plt.subplots(4, 1, figsize=(12, 12), sharex=True)
    fig.suptitle(title, fontsize=16)

    # Indoor temperature
    for z in range(n_zones):
        axs[0].plot(steps, temps[:, z], label=f"Zone {z+1}")
    axs[0].axhline(env.T_set, linestyle="--", label="Setpoint")
    axs[0].set_ylabel("Temperature (°C)")
    axs[0].legend()
    axs[0].grid(True)

    # HVAC actions
    for z in range(n_zones):
        axs[1].step(
            steps,
            hvac_actions[:, z],
            where="post",
            label=f"HVAC Zone {z+1}",
        )
    axs[1].set_ylabel("HVAC level")
    axs[1].legend()
    axs[1].grid(True)

    # Lighting actions
    for z in range(n_zones):
        axs[2].step(
            steps,
            light_actions[:, z],
            where="post",
            label=f"Light Zone {z+1}",
        )
    axs[2].set_ylabel("Light level")
    axs[2].legend()
    axs[2].grid(True)

    # Reward over time
    axs[3].plot(steps, rewards, label="Reward")
    axs[3].set_ylabel("Reward")
    axs[3].set_xlabel("Step")
    axs[3].grid(True)

    plt.tight_layout()
    plt.show()


def plot_controller_comparison(metrics_dict):
    """
    metrics_dict = {
        "RL": {...},
        "RuleBased": {...},
        "PID": {...}
    }
    """
    labels = list(metrics_dict.keys())
    energy = [metrics_dict[k]["avg_energy"] for k in labels]
    comfort = [metrics_dict[k]["avg_comfort_penalty"] for k in labels]
    reward = [metrics_dict[k]["avg_reward"] for k in labels]

    x = np.arange(len(labels))
    width = 0.4

    fig, axs = plt.subplots(1, 3, figsize=(18, 5))

    axs[0].bar(x, energy)
    axs[0].set_title("Energy")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels(labels)
    axs[0].grid(axis="y")

    axs[1].bar(x, comfort)
    axs[1].set_title("Comfort Penalty")
    axs[1].set_xticks(x)
    axs[1].set_xticklabels(labels)
    axs[1].grid(axis="y")

    axs[2].bar(x, reward)
    axs[2].set_title("Total Reward")
    axs[2].set_xticks(x)
    axs[2].set_xticklabels(labels)
    axs[2].grid(axis="y")

    plt.suptitle("Controller Comparison")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    env = MultiZoneBuildingEnv(n_zones=4, seed=0)
    model = PPO.load("ppo_multizone_building")

    # Plot PPO episode
    plot_episode(env, model, title="PPO RL – Episode Visualization")

    # Plot Rule-based
    rb = RuleBasedController(n_zones=4)
    plot_episode(env, rb.select_action, title="Rule-Based – Episode Visualization")

    # Plot PID
    pid = PIDController(n_zones=4)
    plot_episode(env, pid.select_action, title="PID – Episode Visualization")
