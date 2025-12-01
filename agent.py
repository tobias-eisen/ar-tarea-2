from dqn import ReplayMemory, DQN
import cv2
from gymnasium.wrappers import RecordVideo
import math
from matplotlib import pyplot as plt
import numpy as np
import os
import random
import re
import torch as T
import torch.nn as nn
import torch.optim as optim
from tqdm import *
import warnings
warnings.filterwarnings("ignore")

class Agent:
    def __init__(self, env, num_frames, params=None, ckptdir=None):
        self.device = T.device("mps" if T.mps.is_available() else "cpu")
        self.policy_net = DQN(num_frames, env.action_space.n).to(self.device)
        self.target_net = DQN(num_frames, env.action_space.n).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        self.env = env
        self.num_frames = num_frames
        self.t = 0

        if params is not None:
            self.params = params
            self.gamma = T.tensor([params.gamma], device=self.device)
            self.batch_size = params.batch_size
            self.ckptdir = ckptdir
            
            if ckptdir and not os.path.isdir(ckptdir):
                os.makedirs(ckptdir)
            
            self.memory = ReplayMemory(params.memory_depth)
            self.criterion = nn.SmoothL1Loss()
            self.optimizer = optim.AdamW(self.policy_net.parameters(), lr=params.lr, amsgrad=True)

    
    @classmethod
    def from_pretrained(cls, env, model_path="./models/dqn.pth"):
        model = DQN(env.action_space.n)
        agent = cls(model, env, params=None, ckptdir=None)
        agent.policy_net.load_state_dict(T.load(model_path))
        agent.policy_net.eval()
        return agent

    def select_action(self, state):
        sample = random.random()
        exploration_rate = self.params.epsilon_end \
            + (self.params.epsilon_start - self.params.epsilon_end) \
            * math.exp(-1. * self.t / self.params.epsilon_decay)
        if sample > exploration_rate:
            with T.no_grad():
                return self.select_greedy_action(state)
        else: # random action
            return T.tensor([[self.env.action_space.sample()]], device=self.device, dtype=T.long)

    def select_greedy_action(self, state):
        return self.policy_net(state).max(1)[1].view(1, 1)
    
    def preprocess(self, state):
        gray = cv2.cvtColor(state, cv2.COLOR_RGB2GRAY)  # RGB (210,160,3) -> grayscale (210,160)
        resized = cv2.resize(gray, (84, 110), interpolation=cv2.INTER_AREA)  # Resize (210,160) -> (110,84)
        margin = (110 - 84) // 2   
        cropped = resized[margin:margin+84, :]  # crop to center (110,84) -> (84, 84)
        tensor = T.tensor(cropped, dtype=T.float32, device=self.device) / 255.0
        tensor = tensor.unsqueeze(0).unsqueeze(0)  # → (1, 1, 84, 84)
        return tensor
    
    def init_frame_stack(self, initial_frame):
        frame = self.preprocess(initial_frame)
        return T.cat([frame] * self.num_frames, dim=1) # init frame stack with first frame
    
    def update_frame_stack(self, frame_stack, new_frame):
        new_frame_processed = self.preprocess(new_frame)
        # Remove oldest frame and append new frame
        return T.cat([frame_stack[:, 1:, :, :], new_frame_processed], dim=1)
    
    def save(self, final_model=False):
        save_path = os.path.join(self.ckptdir, 'model-{}'.format(self.t))
        if final_model:
            save_path = "./models/dqn.pth"
        T.save(self.policy_net.state_dict(), save_path)
    
    def load_checkpoint(self):
        ckpts = [file for file in os.listdir(self.ckptdir) if 'model' in file]
        steps = [int(re.search(r'\d+', file).group(0)) for file in ckpts]
        latest_ckpt = ckpts[np.argmax(steps)]
        self.t = np.max(steps)
        print("Loading checkpoint: {}".format(latest_ckpt))
        self.policy_net.load_state_dict(T.load(os.path.join(self.ckptdir, latest_ckpt)))
    
    def load_model(self, filename="dqn.pth"):
        self.policy_net.load_state_dict(T.load(f"./models/{filename}"))

    def plot_training_progress(self, metadata, save_path="./plots/training_progress.png"):
        """Plot evaluation scores with moving average."""
        plt.figure(figsize=(10, 6))
        plt.clf()

        eval_T = T.tensor(metadata['test_avg'], dtype=T.float)
        timesteps_T = T.tensor(metadata['timesteps'], dtype=T.long)

        # Eval scores (average over 10 iterations)
        if len(eval_T) > 0:
            plt.plot(timesteps_T.numpy(), eval_T.numpy(), label="Eval Score", marker='o', markersize=4)

        # Moving average over last 100 evaluations
        if len(eval_T) >= 100:
            means = eval_T.unfold(0, 100, 1).mean(1).view(-1)
            means = T.cat((T.zeros(99), means))
            plt.plot(timesteps_T.numpy(), means.numpy(), label="Eval Score MA (100)", linewidth=2)

        plt.xlabel("Timesteps")
        plt.ylabel("Eval Score: avg reward over 10 iterations")
        plt.title("Training Progress (Eval Score)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(save_path)
        plt.close()

    def optimize(self):
        if len(self.memory) < self.batch_size:
            return
        batch = self.memory.sample(self.batch_size)

        non_final_mask = T.tensor(tuple(map(lambda s: s is not None,
                                            batch.next_state)), device=self.device, dtype=T.bool)
        non_final_next_states = T.cat([s for s in batch.next_state
                                                    if s is not None])
        state_batch = T.cat(batch.state)
        action_batch = T.cat(batch.action)
        reward_batch = T.cat(batch.reward)

        state_action_values = self.policy_net(state_batch).gather(1, action_batch)

        next_state_values = T.zeros(self.batch_size, device=self.device)
        with T.no_grad():
            next_state_values[non_final_mask] = self.target_net(non_final_next_states).max(1)[0]
        expected_state_action_values = (next_state_values * self.gamma) + reward_batch

        loss = self.criterion(state_action_values, expected_state_action_values.unsqueeze(1))
        self.optimizer.zero_grad()
        loss.backward()
        T.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()


    def train(self, load=False):
        if load:
            self.load_checkpoint()

        metadata = dict(episode=[], reward=[], timesteps=[], test_avg=[])
        episodes = tqdm(range(self.params.episodes), unit='episode')

        for episode in episodes:
            obs, _ = self.env.reset()
            state = self.init_frame_stack(obs)

            total_reward = 0.0
            done = False
            while not done:
                action = self.select_action(state)
                observation, reward, terminated, truncated, _ = self.env.step(action.item())
                next_state = self.update_frame_stack(state, observation)
                reward_tensor = T.tensor([reward], device=self.device, dtype=T.float32)

                if terminated:
                    next_state_to_store = None
                else:
                    next_state_to_store = next_state.detach().clone()
        
                self.memory.push(state, action, next_state_to_store, reward_tensor)
                self.optimize()

                if self.t % self.params.update_interval == 0:
                    self.target_net.load_state_dict(self.policy_net.state_dict())

                if self.t % 50 == 0 and self.t > 0:
                    episodes.set_description(f"t = {self.t}")

                if self.t % self.params.save_interval == 0 and self.t > 0:
                    self.save()

                if self.t % self.params.test_interval == 0 and self.t > 0:
                    # test_data = self.eval(record_video=True, video_file_suffix=f"_{self.t}")
                    test_data = self.eval()
                    test_avg = np.mean(test_data['reward'])
                    metadata['timesteps'].append(self.t)
                    metadata['test_avg'].append(test_avg)
                    
                    # Plot training progress
                    self.plot_training_progress(metadata, save_path="./plots/training_progress.png")

                total_reward += reward
                self.t += 1
                state = next_state
                done = terminated or truncated

            metadata['episode'].append(episode)
            metadata['reward'].append(total_reward)

        plt.figure()
        plt.scatter(metadata['episode'], metadata['reward'])
        plt.xlim(0, self.params.episodes)
        plt.xlabel("Episode")
        plt.ylabel("Return")
        plt.savefig("./plots/dqn_training.png")
        plt.close()
        self.save(final_model=True)
        self.env.close()
        return metadata


    def eval(self, num_episodes=10, record_video=False, video_dir='./videos/custom_dqn', video_file_suffix=""):
        metadata = dict(episode=[], reward=[])
        env = self.env if not record_video else RecordVideo(
            self.env, 
            video_dir,
            episode_trigger=lambda x: x == 0,
            name_prefix=f"dqn{video_file_suffix}"
        )

        for episode in range(num_episodes):
            obs, _ = env.reset()
            state = self.init_frame_stack(obs)

            total_reward = 0.0
            done = False
            while not done:
                action = self.select_greedy_action(state)
                observation, reward, terminated, truncated, _ = env.step(action.item())
                done = terminated or truncated
                total_reward += reward
                
                if not terminated:
                    state = self.update_frame_stack(state, observation)

            metadata['episode'].append(episode)
            metadata['reward'].append(total_reward)

        return metadata
