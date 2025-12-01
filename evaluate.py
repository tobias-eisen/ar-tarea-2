import numpy as np
import gymnasium as gym
from stable_baselines3 import DQN, PPO
import time
from agent import Agent
from dqn import DQN as CustomDQN

# ALE env registration
from ale_py import ALEInterface
import ale_py
from stable_baselines3.common.vec_env import VecVideoRecorder, DummyVecEnv
ale = ALEInterface()
gym.register_envs(ale_py)


def evaluate_baseline_models(model, env, num_episodes):
    rewards = []

    for ep in range(num_episodes):
        obs, _ = env.reset()
        done = False
        ep_reward = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_reward += reward
            done = terminated or truncated

        rewards.append(ep_reward)

    env.close()
    return np.mean(rewards), np.std(rewards)


if __name__ == "__main__":
    N_EVAL_EPISODES = 100
    TIMESTEPS = 100000

    # Evaluate Custom DQN Agent
    print(f"Evaluating Custom DQN agent over {N_EVAL_EPISODES} episodes...")
    custom_dqn_env = gym.make("ALE/Frogger-v5", render_mode="rgb_array")
    custom_dqn = Agent(env=custom_dqn_env, num_frames=4)
    custom_dqn.load_model("dqn_best_model.pth")
    custom_metadata = custom_dqn.eval(N_EVAL_EPISODES, record_video=True, video_dir="./videos")
    custom_dqn_mean = np.mean(custom_metadata['reward'])
    custom_dqn_std = np.std(custom_metadata['reward'])
    custom_dqn_env.close()

    # Evaluate DQN baseline
    print(f"Evaluating DQN baseline over {N_EVAL_EPISODES} episodes...")
    dqn_env = gym.make("ALE/Frogger-v5", render_mode="rgb_array")
    dqn = DQN.load(f"./models/dqn_baseline_{TIMESTEPS}", env=dqn_env, device="mps")
    dqn_mean, dqn_std = evaluate_baseline_models(dqn, dqn_env, N_EVAL_EPISODES)
    
    # Record DQN video
    print("Recording DQN video...")
    dqn_video_env = DummyVecEnv([lambda: gym.make("ALE/Frogger-v5", render_mode="rgb_array")])
    dqn_video_env = VecVideoRecorder(dqn_video_env, "./videos", 
                                      record_video_trigger=lambda x: x == 0,
                                      video_length=1000,
                                      name_prefix=f"dqn_baseline_{TIMESTEPS}")
    obs = dqn_video_env.reset()
    for _ in range(1000):
        action, _ = dqn.predict(obs, deterministic=True)
        obs, _, done, _ = dqn_video_env.step(action)
        time.sleep(0.1)
        if done[0]:
            break
    dqn_video_env.close()
    
    # Evaluate PPO baseline
    print(f"Evaluating PPO baseline over {N_EVAL_EPISODES} episodes...")
    ppo_env = gym.make("ALE/Frogger-v5", render_mode="rgb_array")
    ppo = PPO.load(f"./models/ppo_baseline_{TIMESTEPS}", env=ppo_env, device="mps")
    ppo_mean, ppo_std = evaluate_baseline_models(ppo, ppo_env, N_EVAL_EPISODES)
    
    # Record PPO video
    print("Recording PPO video...")
    ppo_video_env = DummyVecEnv([lambda: gym.make("ALE/Frogger-v5", render_mode="rgb_array")])
    ppo_video_env = VecVideoRecorder(ppo_video_env, "./videos",
                                      record_video_trigger=lambda x: x == 0,
                                      video_length=1000,
                                      name_prefix=f"ppo_baseline_{TIMESTEPS}")
    obs = ppo_video_env.reset()
    for _ in range(1000):
        action, _ = ppo.predict(obs, deterministic=True)
        obs, _, done, _ = ppo_video_env.step(action)
        time.sleep(0.1)
        if done[0]:
            break
    ppo_video_env.close()
    
    with open("stats.txt", "w") as f:
        f.write(f"Custom DQN: {custom_dqn_mean:.2f} ± {custom_dqn_std:.2f}\n")
        f.write(f"DQN Baseline: {dqn_mean:.2f} ± {dqn_std:.2f}\n")
        f.write(f"PPO Baseline: {ppo_mean:.2f} ± {ppo_std:.2f}\n")
    