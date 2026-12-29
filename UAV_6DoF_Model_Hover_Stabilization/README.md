### 6DoF Model Drone Hover Stabilization via Reinforcement Learning Methods
#### Explanation:
##### This is a research project including 6DoF non-linear model of drone as a
##### custom simulation environment for RL-agent policy.
##### For experiments I use three algorithms for comparison: PID, PPO, SAC.

#### Main goal:
##### Research and explore possibilities of SAC algorithm for
##### drone hover stabilization task on certain height.
#### Project versions:

#### 1. Via TensorFlow and custom SAC algorithm creation. Dir - custom_TF_6DoF_simulator.
##### Main goal: was to create manualy SAC algorithm for deeper understanding this RL
##### algorithm and modify it for experiments. Also I practiced with creating custom
##### SAC off-policy buffer and modified it for policy improvement purposes.

#### 2. Via PyTorch and StableBaselines3. Dir - PyTorch_6DoF_simulations.
##### Main goal: using custom 6DoF non-linear drone model as simulation environment,
##### integrate to SB3 and research and experiment with diff external conditions and 
##### 6DoF init parameters to find good SAC policy for hover stabilization task on some
##### period of time.
