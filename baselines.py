from agent import *
from dqn import *
import gymnasium as gym
from stable_baselines3 import DQN, PPO, DDPG
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.results_plotter import plot_results
from stable_baselines3.common import results_plotter
import torch as T

# ALE env registration
from ale_py import ALEInterface
import ale_py
ale = ALEInterface()
gym.register_envs(ale_py)


if __name__ == "__main__":
    TIMESTEPS = 100000
    # Create plots and models directories
    os.makedirs("./plots", exist_ok=True)
    os.makedirs("./models", exist_ok=True)
    
    # DQN (baseline)
    dqn_env = gym.make("ALE/Frogger-v5", render_mode="rgb_array")
    log_dir = f"tmp_dqn_{TIMESTEPS}/" # temporary logging directory for plotting stable baselines
    os.makedirs(log_dir, exist_ok=True)
    dqn_env = Monitor(dqn_env, log_dir)
    dqn = DQN("CnnPolicy", dqn_env, verbose=1, device="mps")
    print("Training DQN...")
    dqn.learn(total_timesteps=TIMESTEPS)
    dqn.save(f"./models/dqn_baseline_{TIMESTEPS}")
    plot_results([log_dir], TIMESTEPS, results_plotter.X_TIMESTEPS, "Frogger DQN training")
    plt.savefig(f"./plots/dqn_sb_training_{TIMESTEPS}.png")
    plt.close()

    # PPO
    ppo_env = gym.make("ALE/Frogger-v5", render_mode="rgb_array")
    log_dir = f"tmp_ppo_{TIMESTEPS}/" # temporary logging directory for plotting stable baselines
    os.makedirs(log_dir, exist_ok=True)
    ppo_env = Monitor(ppo_env, log_dir)
    ppo = PPO("CnnPolicy", ppo_env, verbose=1, device="mps")
    print("Training PPO...")
    ppo.learn(total_timesteps=TIMESTEPS)
    ppo.save(f"./models/ppo_baseline_{TIMESTEPS}")
    plot_results([log_dir], TIMESTEPS, results_plotter.X_TIMESTEPS, "Frogger PPO training")
    plt.savefig(f"./plots/ppo_sb_training_{TIMESTEPS}.png")
    plt.close()