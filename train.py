from agent import *
from dqn import *
import gymnasium as gym
from types import SimpleNamespace

# ALE env registration
from ale_py import ALEInterface
import ale_py
ale = ALEInterface()
gym.register_envs(ale_py)


if __name__ == "__main__":
    params = SimpleNamespace(
        batch_size=32,
        update_interval=int(10000),
        test_interval=int(1000),
        save_interval=int(10000),
        episodes=int(100),
        memory_depth=int(10000),
        epsilon_start=0.9,
        epsilon_end=0.1,
        epsilon_decay=0.995,
        gamma=0.99,
        lr=2e-4
    )

    env = gym.make("ALE/Frogger-v5", render_mode="rgb_array")
    agent = Agent(
        env=env,
        num_frames=4,
        params=params,
        ckptdir='checkpoints'
    )
    agent.train()