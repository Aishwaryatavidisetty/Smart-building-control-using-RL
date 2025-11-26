# building_env.py
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple


class MultiZoneBuildingEnv(gym.Env):
    """
    Multi-zone building control environment.
    100% compatible with Gymnasium + Stable-Baselines3 v2+.
    """
    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        n_zones: int = 4,
        episode_length_steps: int = 96,
        dt_hours: float = 0.25,
        T_init: float = 24.0,
        T_set: float = 24.0,
        comfort_tolerance: float = 1.5,
        C: float = 3.0,
        U: float = 0.5,
        hvac_power_levels=None,
        light_power_levels=None,
        alpha_energy: float = 1.7,
        beta_comfort: float = 1.0,
        gamma_switch: float = 0.1,
        seed: Optional[int] = None,
    ):
        super().__init__()

        self.n_zones = n_zones
        self.episode_length_steps = episode_length_steps
        self.dt_hours = dt_hours

        self.T_init = T_init
        self.T_set = T_set
        self.comfort_tolerance = comfort_tolerance

        self.C = C
        self.U = U

        # HVAC power tuning
        if hvac_power_levels is None:
            hvac_power_levels = np.array([0, 1.2, 2.5], dtype=np.float32)

        if light_power_levels is None:
            light_power_levels = np.array([0.0, 0.5, 1.0], dtype=np.float32)

        self.hvac_power_levels = hvac_power_levels
        self.light_power_levels = light_power_levels

        # Reward weights
        self.alpha_energy = alpha_energy
        self.beta_comfort = beta_comfort
        self.gamma_switch = gamma_switch

        # ====== IMPORTANT: Add Energy Normalization Term ======
        self.max_possible_energy = self.n_zones * (
            self.hvac_power_levels.max() + self.light_power_levels.max()
        )
        # =======================================================

        # RNG
        self.rng = np.random.default_rng(seed)

        # Action space
        self.action_space = spaces.MultiDiscrete(
            [len(hvac_power_levels), len(light_power_levels)] * n_zones
        )

        # Observation space
        low = np.array([0, 0, 0] * n_zones + [-10, -1, -1])
        high = np.array([40, 1, 1] * n_zones + [50, 1, 1])

        self.observation_space = spaces.Box(low, high, dtype=np.float32)

        self.step_idx = 0
        self.T_indoor = None
        self.prev_action = None


    # ========== Helper Functions ==========

    def _outdoor_temp(self, step):
        t = (step % self.episode_length_steps) / self.episode_length_steps
        return 30 + 8 * np.sin(2 * np.pi * (t - 0.25))

    def _occupancy(self, step):
        hour = (step % self.episode_length_steps) * self.dt_hours
        occ = 1.0 if (9 <= hour <= 18) else 0.0
        return np.ones(self.n_zones) * occ

    def _occupancy_pred(self, occ):
        noise = self.rng.normal(0, 0.1, occ.shape)
        return np.clip(occ + noise, 0, 1)

    def _time_features(self, step) -> Tuple[float, float]:
        frac = (step % self.episode_length_steps) / self.episode_length_steps
        return np.sin(2 * np.pi * frac), np.cos(2 * np.pi * frac)

    def _temp_update(self, T, T_out, hvac):
        eta = 0.8
        dTdt = (self.U / self.C) * (T_out - T) - (eta / self.C) * hvac
        return T + dTdt * self.dt_hours

    def _obs(self):
        occ = self._occupancy(self.step_idx)
        occ_pred = self._occupancy_pred(occ)
        T_out = self._outdoor_temp(self.step_idx)
        sin_t, cos_t = self._time_features(self.step_idx)

        obs = []
        for z in range(self.n_zones):
            obs.extend([self.T_indoor[z], occ[z], occ_pred[z]])

        obs.extend([T_out, sin_t, cos_t])
        return np.array(obs, dtype=np.float32)

    # ========== Gymnasium API ==========

    def reset(self, *, seed: Optional[int] = None, options=None):
        super().reset(seed=seed)

        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.step_idx = 0
        self.T_indoor = self.T_init + self.rng.normal(0, 0.5, self.n_zones)
        self.prev_action = np.zeros(self.n_zones * 2, dtype=int)

        return self._obs(), {}

    def step(self, action):

        hvac_levels = action[0::2]
        light_levels = action[1::2]

        hvac_power = self.hvac_power_levels[hvac_levels]
        light_power = self.light_power_levels[light_levels]

        occ = self._occupancy(self.step_idx)
        T_out = self._outdoor_temp(self.step_idx)

        self.T_indoor = self._temp_update(self.T_indoor, T_out, hvac_power)

        # --- Reward ---

        E_total = float(hvac_power.sum() + light_power.sum())
        comfort_err = np.maximum(0, np.abs(self.T_indoor - self.T_set) - self.comfort_tolerance)
        # ==== Comfort Deadband Fix ====
        for z in range(self.n_zones):
            if abs(self.T_indoor[z] - self.T_set) < 0.8:
                comfort_err[z] = 0.0
        comfort_penalty = float((comfort_err * (1 + 4 * occ)).sum())
        switch_penalty = int((action != self.prev_action).sum())

        # === Energy Normalization ===
        E_norm = E_total / self.max_possible_energy
        # ============================

        reward = -(
            self.alpha_energy * E_norm +
            self.beta_comfort * comfort_penalty +
            self.gamma_switch * switch_penalty
        )

        self.prev_action = action.copy()

        self.step_idx += 1
        terminated = self.step_idx >= self.episode_length_steps
        truncated = False

        obs = self._obs()

        info = {
            "T_indoor": self.T_indoor,
            "E_total": E_total,
            "comfort_penalty": comfort_penalty,
            "switch_penalty": switch_penalty,
        }

        return obs, reward, terminated, truncated, info

    def render(self):
        print(f"Step={self.step_idx}, Temps={self.T_indoor}")
