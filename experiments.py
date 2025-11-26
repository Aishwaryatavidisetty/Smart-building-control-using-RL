import numpy as np
from stable_baselines3 import PPO
import time

from building_env import MultiZoneBuildingEnv
from controllers import RuleBasedController, PIDController


# ============================================================
# Evaluate a policy (RL, Rule-Based, or PID)
# ============================================================
def evaluate_policy(env, policy, n_episodes=10, deterministic=True):
    episode_rewards = []
    episode_energy = []
    episode_comfort = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        done = False
        ep_reward = 0
        ep_energy = 0
        ep_comfort = 0

        while not done:
            # PPO model
            if hasattr(policy, "predict"):
                action, _ = policy.predict(obs, deterministic=deterministic)
            else:
                # Rule-Based or PID
                action = policy(obs)

            obs, reward, terminated, truncated, info = env.step(action)

            done = terminated or truncated

            ep_reward += reward
            ep_energy += info["E_total"]
            ep_comfort += info["comfort_penalty"]

        episode_rewards.append(ep_reward)
        episode_energy.append(ep_energy)
        episode_comfort.append(ep_comfort)

    return {
        "avg_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "avg_energy": float(np.mean(episode_energy)),
        "std_energy": float(np.std(episode_energy)),
        "avg_comfort_penalty": float(np.mean(episode_comfort)),
        "std_comfort_penalty": float(np.std(episode_comfort)),
    }


# ============================================================
# Main Evaluation
# ============================================================
if __name__ == "__main__":

    print("\n=== Reinforcement Learning Building Control Evaluation ===\n")

    # -----------------------
    # Load PPO Model (4 zones)
    # -----------------------
    try:
        model = PPO.load("ppo_multizone_building")
        print("Loaded PPO model successfully.\n")
    except Exception as e:
        print(f"❌ Failed to load PPO model: {e}")
        exit()

    # -----------------------
    # Create 4-zone environment
    # -----------------------
    env = MultiZoneBuildingEnv(
        n_zones=4,
        episode_length_steps=96,   # 1 day
        T_set=24.0,
        comfort_tolerance=1.0,
        hvac_power_levels=np.array([0, 1.5, 3.0], dtype=np.float32),
        alpha_energy=2.0,
        beta_comfort=1.0,
        gamma_switch=0.1,
    )

    # -----------------------
    # Evaluate PPO RL Agent
    # -----------------------
    print("Evaluating PPO agent...")
    rl_results = evaluate_policy(env, model, n_episodes=30)

    # -----------------------
    # Evaluate Rule-Based Controller
    # -----------------------
    print("Evaluating Rule-Based Controller...")
    rb_policy = RuleBasedController(n_zones=4)
    rb_results = evaluate_policy(env, rb_policy.select_action, n_episodes=30)

    # -----------------------
    # Evaluate PID Controller
    # -----------------------
    print("Evaluating PID Controller...")
    pid_policy = PIDController(n_zones=4)
    pid_results = evaluate_policy(env, pid_policy.select_action, n_episodes=30)

    # -----------------------
    # Print Results
    # -----------------------
    print("\n=================== FINAL RESULTS ===================\n")

    print("PPO RL Controller:")
    print(f"  Avg Reward          : {rl_results['avg_reward']:.2f}")
    print(f"  Avg Energy          : {rl_results['avg_energy']:.2f}")
    print(f"  Avg Comfort Penalty : {rl_results['avg_comfort_penalty']:.2f}")
    print("---------------------------------------------------\n")

    print("Rule-Based Controller:")
    print(f"  Avg Reward          : {rb_results['avg_reward']:.2f}")
    print(f"  Avg Energy          : {rb_results['avg_energy']:.2f}")
    print(f"  Avg Comfort Penalty : {rb_results['avg_comfort_penalty']:.2f}")
    print("---------------------------------------------------\n")

    print("PID Controller:")
    print(f"  Avg Reward          : {pid_results['avg_reward']:.2f}")
    print(f"  Avg Energy          : {pid_results['avg_energy']:.2f}")
    print(f"  Avg Comfort Penalty : {pid_results['avg_comfort_penalty']:.2f}")
    print("---------------------------------------------------\n")

    print("\n=============== PERFORMANCE SUMMARY ===============\n")

    print(f"🏆 Lowest Energy Use        : "
          f"{'PPO RL' if rl_results['avg_energy'] < rb_results['avg_energy'] and rl_results['avg_energy'] < pid_results['avg_energy'] else 'Rule-Based / PID'}")

    print(f"😌 Lowest Comfort Penalty   : "
          f"{'PPO RL' if rl_results['avg_comfort_penalty'] < rb_results['avg_comfort_penalty'] and rl_results['avg_comfort_penalty'] < pid_results['avg_comfort_penalty'] else 'Rule-Based / PID'}")

    print(f"⭐ Highest Reward Overall    : "
          f"{'PPO RL' if rl_results['avg_reward'] > rb_results['avg_reward'] and rl_results['avg_reward'] > pid_results['avg_reward'] else 'Rule-Based / PID'}")

    print("\n====================================================\n")
