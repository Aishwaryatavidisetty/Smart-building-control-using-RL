import numpy as np

class RuleBasedController:
    def __init__(self, n_zones, T_set=24.0, comfort_tol=1.0):
        self.n_zones = n_zones
        self.T_set = T_set
        self.comfort_tol = comfort_tol

    def select_action(self, obs):
        # obs = [T1, occ1, light1,  T2, occ2, light2, ..., outdoor, sin_t, cos_t]
        
        temps = obs[0 : 3*self.n_zones : 3]               # zone temperatures
        occ    = obs[1 : 3*self.n_zones : 3]              # occupancy
        # lights ignored for RB

        hvac_actions = []
        light_actions = []

        for z in range(self.n_zones):
            T = temps[z]
            O = occ[z]

            # Simple temperature-based rule
            if T > self.T_set + self.comfort_tol:
                hvac_actions.append(2)   # max cooling
            elif T < self.T_set - self.comfort_tol:
                hvac_actions.append(1)   # mild cooling/heating
            else:
                hvac_actions.append(0)   # off

            # Light rule based on occupancy
            if O > 0.5:
                light_actions.append(2)
            else:
                light_actions.append(0)

        # Combine into MultiDiscrete action format
        action = []
        for h, l in zip(hvac_actions, light_actions):
            action.append(h)
            action.append(l)

        return np.array(action, dtype=np.int32)


class PIDController:
    def __init__(self, n_zones, T_set=24.0, kp=1.2, ki=0.1, kd=0.0):
        self.n_zones = n_zones
        self.T_set = T_set
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral = np.zeros(n_zones)
        self.prev_error = np.zeros(n_zones)

    def select_action(self, obs):
        temps = obs[0 : 3*self.n_zones : 3]
        hvac_actions = []
        light_actions = []

        for z in range(self.n_zones):
            error = self.T_set - temps[z]

            # PID control
            self.integral[z] += error
            derivative = error - self.prev_error[z]
            output = self.kp * error + self.ki * self.integral[z] + self.kd * derivative
            self.prev_error[z] = error

            # Map PID output → discrete levels
            if output > 1.0:
                hvac_actions.append(2)
            elif output > 0.3:
                hvac_actions.append(1)
            else:
                hvac_actions.append(0)

            # Light = always ON for demo
            light_actions.append(2)

        action = []
        for h, l in zip(hvac_actions, light_actions):
            action.append(h)
            action.append(l)

        return np.array(action, dtype=np.int32)
