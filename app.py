# app.py - Advanced Streamlit Demo for RL Building Control

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import requests

from stable_baselines3 import PPO

from building_env import MultiZoneBuildingEnv
from controllers import RuleBasedController, PIDController
from visualize_results import rollout


# ==========================================================
# Optional: subclass env to allow custom outdoor temperature profile
# ==========================================================

class RealWeatherEnv(MultiZoneBuildingEnv):
    def __init__(self, outdoor_profile=None, **kwargs):
        super().__init__(**kwargs)
        self.outdoor_profile = outdoor_profile

    def _outdoor_temp(self, step):
        if self.outdoor_profile is not None and step < len(self.outdoor_profile):
            return float(self.outdoor_profile[step])
        return super()._outdoor_temp(step)


# ==========================================================
# Streamlit Page Setup
# ==========================================================
st.set_page_config(
    page_title="Smart Building RL Control",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🏢 Smart Building Control using Reinforcement Learning (PPO)")
st.markdown("""
This interactive demo compares:
- **PPO RL Agent**
- **Rule-Based Controller**
- **PID Controller**

on a multi-zone building with HVAC + lighting.

Use the sidebar to tweak the environment, reward, weather, and controller selection.
""")


# ==========================================================
# Sidebar – Simulation Controls (with unique keys)
# ==========================================================
st.sidebar.header("⚙ Simulation Controls")

# FIXED: PPO model is trained for 4 zones only
n_zones = 4
st.sidebar.info("PPO model trained for a 4-zone apartment layout.")

controller_choice = st.sidebar.multiselect(
    "Select Controllers to Simulate",
    ["PPO RL", "Rule-Based", "PID"],
    default=["PPO RL", "Rule-Based"],
    key="controller_choice"
)

n_days = st.sidebar.slider(
    "Number of days",
    min_value=1, max_value=7, value=1,
    key="n_days_slider"
)

dt_hours = 0.25
episode_hours = 24 * n_days
episode_steps = int(episode_hours / dt_hours)

T_set = st.sidebar.slider(
    "Temperature Setpoint (°C)",
    min_value=20.0, max_value=26.0, value=24.0, step=0.5,
    key="tset_slider"
)

comfort_tol = st.sidebar.slider(
    "Comfort Tolerance (°C)",
    min_value=0.5, max_value=3.0, value=1.0, step=0.1,
    key="comfort_tol_slider"
)

# Reward weights
st.sidebar.subheader("🏆 Reward Weights")

alpha_energy = st.sidebar.slider(
    "α (Energy weight)",
    min_value=0.1, max_value=3.0, value=2.0, step=0.1,
    key="alpha_energy_slider"
)

beta_comfort = st.sidebar.slider(
    "β (Comfort weight)",
    min_value=0.1, max_value=3.0, value=1.0, step=0.1,
    key="beta_comfort_slider"
)

gamma_switch = st.sidebar.slider(
    "γ (Switching penalty weight)",
    min_value=0.0, max_value=0.5, value=0.1, step=0.01,
    key="gamma_switch_slider"
)

# HVAC power
hvac_max = st.sidebar.slider(
    "Max HVAC Power (kW equivalent)",
    min_value=2.0, max_value=6.0, value=3.0, step=0.5,
    key="hvac_max_slider"
)
hvac_levels = np.array([0.0, hvac_max / 2.0, hvac_max], dtype=np.float32)

# Weather Options
st.sidebar.subheader("🌤 Weather Settings")

use_real_weather = st.sidebar.checkbox(
    "Use real weather (OpenWeatherMap)",
    key="weather_checkbox"
)
city_name = st.sidebar.text_input(
    "City name (for weather)", "Bengaluru",
    key="city_name_input"
)
owm_api_key = st.sidebar.text_input(
    "OpenWeatherMap API key (optional)",
    type="password",
    key="api_key_input"
)

# Dynamic Pricing
st.sidebar.subheader("⚡ Dynamic Electricity Pricing")

use_dynamic_pricing = st.sidebar.checkbox(
    "Enable time-of-day pricing",
    value=True,
    key="pricing_checkbox"
)

base_price = st.sidebar.slider(
    "Base price (₹/kWh)",
    min_value=3.0, max_value=10.0, value=5.0, step=0.5,
    key="base_price_slider"
)

peak_price = st.sidebar.slider(
    "Peak-hour additional price (₹/kWh)",
    min_value=0.0, max_value=10.0, value=5.0, step=0.5,
    key="peak_price_slider"
)

peak_start = st.sidebar.slider(
    "Peak start hour",
    min_value=16, max_value=20, value=18,
    key="peak_start_slider"
)

peak_end = st.sidebar.slider(
    "Peak end hour",
    min_value=20, max_value=23, value=21,
    key="peak_end_slider"
)

run_button = st.sidebar.button("🚀 Run Simulation", key="run_button_key")


# ==========================================================
# Load PPO model (cached)
# ==========================================================
@st.cache_resource
def load_ppo_model():
    try:
        return PPO.load("ppo_multizone_building")
    except Exception as e:
        st.error(f"❌ PPO model not found or failed to load: {e}")
        return None


# ==========================================================
# Helper: Fetch real weather profile
# ==========================================================
def get_real_weather_profile(city: str, api_key: str, total_hours: int, dt_hours: float = 0.25):
    if not api_key:
        st.warning("No API key provided; using synthetic outdoor temperature instead.")
        return None

    try:
        url = (
            "http://api.openweathermap.org/data/2.5/forecast"
            f"?q={city}&appid={api_key}&units=metric"
        )
        resp = requests.get(url, timeout=5)
        data = resp.json()
        if "list" not in data:
            st.warning("Could not parse weather data; using synthetic profile.")
            return None

        temps_3h = [entry["main"]["temp"] for entry in data["list"]]
        times_3h = np.arange(len(temps_3h)) * 3.0

        target_times = np.arange(0, total_hours, dt_hours)
        temps_resampled = np.interp(target_times, times_3h, temps_3h)
        return temps_resampled
    except Exception as e:
        st.warning(f"Weather API error: {e}; using synthetic profile.")
        return None


# ==========================================================
# Helper: Build dynamic price profile
# ==========================================================
def build_price_profile(n_steps: int, dt_hours: float, base_price: float, peak_price: float,
                        peak_start: int, peak_end: int):
    hours = np.arange(n_steps) * dt_hours
    price = np.ones(n_steps) * base_price
    if use_dynamic_pricing:
        peak_mask = (hours % 24 >= peak_start) & (hours % 24 <= peak_end)
        price[peak_mask] += peak_price
    return price, hours


# ==========================================================
# MAIN: Run Simulation
# ==========================================================
if run_button:

    if "PPO RL" in controller_choice and n_zones != 4:
        st.warning("PPO RL was trained only for 4 zones. For n_zones ≠ 4, RL results may be invalid.")

    st.subheader("🔄 Running simulations...")
    results = {}

    total_hours = int(episode_steps * dt_hours)

    outdoor_profile = None
    if use_real_weather:
        outdoor_profile = get_real_weather_profile(city_name, owm_api_key, total_hours, dt_hours)

    for ctrl in controller_choice:
        st.markdown(f"### 🎛 Controller: **{ctrl}**")

        if outdoor_profile is not None:
            env = RealWeatherEnv(
                n_zones=n_zones,
                episode_length_steps=episode_steps,
                T_set=T_set,
                comfort_tolerance=comfort_tol,
                hvac_power_levels=hvac_levels,
                alpha_energy=alpha_energy,
                beta_comfort=beta_comfort,
                gamma_switch=gamma_switch,
                outdoor_profile=outdoor_profile,
            )
        else:
            env = MultiZoneBuildingEnv(
                n_zones=n_zones,
                episode_length_steps=episode_steps,
                T_set=T_set,
                comfort_tolerance=comfort_tol,
                hvac_power_levels=hvac_levels,
                alpha_energy=alpha_energy,
                beta_comfort=beta_comfort,
                gamma_switch=gamma_switch,
            )

        if ctrl == "PPO RL":
            model = load_ppo_model()
            if model is None:
                st.warning("Skipping PPO RL due to missing model.")
                continue
            policy = model
        elif ctrl == "Rule-Based":
            rb = RuleBasedController(n_zones=n_zones)
            policy = rb.select_action
        else:
            pid = PIDController(n_zones=n_zones)
            policy = pid.select_action

        temps, hvac, light, rewards, energies, comfort = rollout(env, policy)

        results[ctrl] = {
            "temps": temps,
            "hvac": hvac,
            "light": light,
            "rewards": rewards,
            "energy": energies,
            "comfort": comfort,
        }

        st.success(f"✅ Finished simulation for **{ctrl}**")

    if not results:
        st.stop()

    n_steps = next(iter(results.values()))["temps"].shape[0]
    price_profile, hours = build_price_profile(
        n_steps, dt_hours, base_price, peak_price, peak_start, peak_end
    )

    # ======================================================
    # Time navigation slider
    # ======================================================
    st.header("⏱ Time Navigation and Live View (per-step)")

    max_step = n_steps - 1
    step = st.slider("Select time step", 0, max_step, 0, key="time_step_slider")

    cols = st.columns(len(results))
    for (ctrl, data), col in zip(results.items(), cols):
        with col:
            col.markdown(f"**{ctrl} – Step {step}**")
            t_vals = data["temps"][step]
            col.write("Zone temperatures (°C):")
            col.write({f"Zone {i+1}": float(t_vals[i]) for i in range(len(t_vals))})
            h_vals = data["hvac"][step]
            col.write("HVAC levels:")
            col.write({f"Zone {i+1}": int(h_vals[i]) for i in range(len(h_vals))})

    st.info("Drag the slider to 'scrub' through the episode over time.")

    # ======================================================
    # Detailed plots for each controller
    # ======================================================
    for ctrl, data in results.items():
        st.header(f"📊 Detailed Plots – {ctrl}")

        temps = data["temps"]
        hvac = data["hvac"]
        light = data["light"]
        rewards = data["rewards"]
        energies = data["energy"]
        comfort = data["comfort"]

        n_steps = temps.shape[0]
        steps = np.arange(n_steps)
        time_hours = steps * dt_hours

        # Temperature
        fig1, ax1 = plt.subplots(figsize=(10, 4))
        for z in range(temps.shape[1]):
            ax1.plot(time_hours, temps[:, z], label=f"Zone {z+1}")
        ax1.axhline(T_set, linestyle="--", color="gray", label="Setpoint")
        ax1.set_xlabel("Time (hours)")
        ax1.set_ylabel("Temperature (°C)")
        ax1.set_title("Indoor Temperature")
        ax1.grid()
        ax1.legend()
        st.pyplot(fig1)

        # HVAC levels
        fig2, ax2 = plt.subplots(figsize=(10, 3))
        for z in range(hvac.shape[1]):
            ax2.step(time_hours, hvac[:, z], where="post", label=f"HVAC Zone {z+1}")
        ax2.set_xlabel("Time (hours)")
        ax2.set_ylabel("HVAC Level")
        ax2.set_title("HVAC Actions")
        ax2.grid()
        ax2.legend()
        st.pyplot(fig2)

        # Lighting levels
        fig3, ax3 = plt.subplots(figsize=(10, 3))
        for z in range(light.shape[1]):
            ax3.step(time_hours, light[:, z], where="post", label=f"Light Zone {z+1}")
        ax3.set_xlabel("Time (hours)")
        ax3.set_ylabel("Light Level")
        ax3.set_title("Lighting Actions")
        ax3.grid()
        ax3.legend()
        st.pyplot(fig3)

        # Reward
        fig4, ax4 = plt.subplots(figsize=(10, 3))
        ax4.plot(time_hours, rewards)
        ax4.set_xlabel("Time (hours)")
        ax4.set_ylabel("Reward")
        ax4.set_title("Reward Over Time")
        ax4.grid()
        st.pyplot(fig4)

        # Summary + cost
        total_energy = float(np.sum(energies))
        total_comfort = float(np.sum(comfort))
        total_reward = float(np.sum(rewards))
        total_cost = float(np.sum(energies * price_profile[:len(energies)] * dt_hours))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Energy (kWh eq.)", f"{total_energy * dt_hours:.2f}")
        c2.metric("Total Comfort Penalty", f"{total_comfort:.2f}")
        c3.metric("Total Reward", f"{total_reward:.2f}")
        c4.metric("Total Cost (₹)", f"{total_cost:.2f}")

        # Floor-plan style heatmap
        # ---------------- REALISTIC FLOOR PLAN HEATMAP (LAYOUT D) ----------------
        st.subheader("🏠 Realistic Apartment Floor-Plan Temperature Heatmap (Final Step)")

        # Ensure PPO & environment are using 4 zones
        if n_zones != 4:
            st.warning("This floor plan is designed for n_zones = 4. Please train PPO for 4 zones.")
        else:
            final_temps = temps[-1]  # last time-step temperatures
            
            fig, ax = plt.subplots(figsize=(8, 6))

            # Room coordinates: (x, y, width, height)
            # Layout:
            # +------------------------+-------------+
            # |       Living Room      |  Bedroom    |
            # |          (Z1)          |    (Z2)     |
            # +------------------------+------+------+
            # |       Kitchen (Z3)            | Bath(Z4)
            # +-------------------------------+---------+

            rooms = {
                0: {"name": "Living Room", "xy": (0, 3), "wh": (4, 3)},
                1: {"name": "Bedroom",     "xy": (4, 3), "wh": (2, 3)},
                2: {"name": "Kitchen",     "xy": (0, 0), "wh": (4, 3)},
                3: {"name": "Bathroom",    "xy": (4, 0), "wh": (2, 3)},
            }

            # Temperature scaling
            vmin = float(np.min(final_temps))
            vmax = float(np.max(final_temps))

            for i in range(4):
                room = rooms[i]
                x, y = room["xy"]
                w, h = room["wh"]
                temp_val = float(final_temps[i])

                # Rectangle representing room
                rect = plt.Rectangle(
                    (x, y), w, h,
                    facecolor=plt.cm.hot((temp_val - vmin) / (vmax - vmin)),
                    edgecolor="black",
                    linewidth=3
                )
                ax.add_patch(rect)

                # Room label + temperature
                
                ax.text(
                    x + w / 2,
                    y + h / 2,
                    f"{room['name']}\n{temp_val:.1f}°C",
                    ha="center",
                    va="center",
                    color="",
                    fontsize=12,
                    fontweight="bold"
                )

            # Layout settings
            ax.set_xlim(0, 6)
            ax.set_ylim(0, 6)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_aspect("equal")
            ax.set_title("Apartment Floor Plan Temperature Map (Final Step)")

            # Colorbar
            sm = plt.cm.ScalarMappable(
                cmap="hot",
                norm=plt.Normalize(vmin=vmin, vmax=vmax)
            )
            sm.set_array([])
            fig.colorbar(sm, ax=ax, label="Temperature (°C)")

            st.pyplot(fig)


    # ======================================================
    # Controller comparison summary
    # ======================================================
    if len(results) > 1:
        st.header("🔬 Controller Comparison Summary")

        names = list(results.keys())
        total_energy = []
        total_comfort = []
        total_reward = []
        total_costs = []

        for name in names:
            data = results[name]
            energies = data["energy"]
            comfort = data["comfort"]
            rewards = data["rewards"]

            energy_sum = float(np.sum(energies))
            comfort_sum = float(np.sum(comfort))
            reward_sum = float(np.sum(rewards))
            cost_sum = float(np.sum(energies * price_profile[:len(energies)] * dt_hours))

            total_energy.append(energy_sum * dt_hours)
            total_comfort.append(comfort_sum)
            total_reward.append(reward_sum)
            total_costs.append(cost_sum)

        comp_table = {
            "Controller": names,
            "Energy (kWh eq.)": total_energy,
            "Comfort Penalty": total_comfort,
            "Total Reward": total_reward,
            "Cost (₹)": total_costs,
        }
        st.dataframe(comp_table)

        fig_comp, axs = plt.subplots(1, 3, figsize=(16, 4))
        axs[0].bar(names, total_energy)
        axs[0].set_title("Total Energy (kWh eq.)")

        axs[1].bar(names, total_comfort)
        axs[1].set_title("Total Comfort Penalty")

        axs[2].bar(names, total_reward)
        axs[2].set_title("Total Reward")

        st.pyplot(fig_comp)

        st.subheader("⚡ Time-of-Day Price Profile")
        fig_price, axp = plt.subplots(figsize=(10, 3))
        axp.plot(hours[:len(price_profile)], price_profile)
        axp.set_xlabel("Time (hours)")
        axp.set_ylabel("Price (₹/kWh)")
        axp.set_title("Dynamic Electricity Price Over Time")
        axp.grid()
        st.pyplot(fig_price)

        st.info("""
**Interpretation tips:**
- Lower energy & cost is better economically.
- Lower comfort penalty means better occupant comfort.
- Higher total reward means the controller optimizes the combined objective.
""")
