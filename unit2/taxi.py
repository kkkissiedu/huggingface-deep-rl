"""
taxi.py — Q-learning on Taxi.

Usage:
    conda activate cuda_pt
    python taxi.py
"""


# %% Imports
import os
import random

import gymnasium as gym
import imageio
import numpy as np
from IPython.display import Video
from tqdm.auto import tqdm


# %% Hyperparameters
ENV_ID = "Taxi-v4"

N_TRAINING_EPISODES = 25000
LEARNING_RATE       = 0.7
GAMMA               = 0.95
MAX_STEPS           = 99

MAX_EPSILON = 1.0
MIN_EPSILON = 0.05
DECAY_RATE  = 0.005

N_EVAL_EPISODES = 100
EVAL_SEED       = [
    16, 54, 165, 177, 191, 191, 120, 80, 149, 178, 48, 38, 6, 125, 174, 73, 50, 172, 100, 148,
    146, 6, 25, 40, 68, 148, 49, 167, 9, 97, 164, 176, 61, 7, 54, 55, 161, 131, 184, 51,
    170, 12, 120, 113, 95, 126, 51, 98, 36, 135, 54, 82, 45, 95, 89, 59, 95, 124, 9, 113,
    58, 85, 51, 134, 121, 169, 105, 21, 30, 11, 50, 65, 12, 43, 82, 145, 152, 97, 106, 55,
    31, 85, 38, 112, 102, 168, 123, 97, 21, 83, 158, 26, 80, 63, 5, 81, 32, 11, 28, 148]

VIDEO_PATH = "videos/taxi.mp4"
VIDEO_FPS  = 2


# %% Q-learning
def initialize_q_table(state_space: int, action_space: int) -> np.ndarray:
    return np.zeros((state_space, action_space))


def greedy_policy(Qtable: np.ndarray, state: int) -> int:
    return np.argmax(Qtable[state])


def epsilon_greedy_policy(Qtable: np.ndarray, state: int, epsilon: float) -> int:
    if random.uniform(0, 1) > epsilon:
        return greedy_policy(Qtable, state)
    return random.randint(0, Qtable.shape[1] - 1)


def train(env: gym.Env, Qtable: np.ndarray, n_training_episodes: int, max_steps: int, learning_rate: float,
          gamma: float, min_epsilon: float, max_epsilon: float, decay_rate: float) -> np.ndarray:
    for episode in tqdm(range(n_training_episodes)):
        epsilon     = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
        state, info = env.reset()

        for step in range(max_steps):
            action = epsilon_greedy_policy(Qtable, state, epsilon)
            new_state, reward, terminated, truncated, info = env.step(action)

            td_error = reward + gamma * np.max(Qtable[new_state]) - Qtable[state][action]
            Qtable[state][action] += learning_rate * td_error

            if terminated or truncated:
                break
            state = new_state

    return Qtable


# %% Evaluation and video
def evaluate_agent(env: gym.Env, max_steps: int, n_eval_episodes: int, Qtable: np.ndarray, seed: list) -> tuple:
    episode_rewards = []
    for episode in tqdm(range(n_eval_episodes)):
        state, info      = env.reset(seed=seed[episode]) if seed else env.reset()
        total_rewards_ep = 0

        for step in range(max_steps):
            state, reward, terminated, truncated, info = env.step(greedy_policy(Qtable, state))
            total_rewards_ep += reward
            if terminated or truncated:
                break
        episode_rewards.append(total_rewards_ep)

    return np.mean(episode_rewards), np.std(episode_rewards)


def record_video(env: gym.Env, Qtable: np.ndarray, path: str, fps: int, max_steps: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state, info = env.reset(seed=random.randint(0, 500))
    frames      = [env.render()]

    for step in range(max_steps):
        state, reward, terminated, truncated, info = env.step(greedy_policy(Qtable, state))
        frames.append(env.render())
        if terminated or truncated:
            break
    imageio.mimsave(path, frames, fps=fps, macro_block_size=1)


# %% Environment
env = gym.make(ENV_ID, render_mode="rgb_array")

state_space  = env.observation_space.n
action_space = env.action_space.n
print(f"{state_space} states, {action_space} actions")


# %% Train
Qtable_taxi = initialize_q_table(state_space, action_space)
Qtable_taxi = train(env, Qtable_taxi, N_TRAINING_EPISODES, MAX_STEPS, LEARNING_RATE,
                    GAMMA, MIN_EPSILON, MAX_EPSILON, DECAY_RATE)


# %% Evaluate
mean_reward, std_reward = evaluate_agent(env, MAX_STEPS, N_EVAL_EPISODES, Qtable_taxi, EVAL_SEED)
print(f"Mean reward = {mean_reward:.2f} +/- {std_reward:.2f}")


# %% Replay
record_video(env, Qtable_taxi, VIDEO_PATH, VIDEO_FPS, MAX_STEPS)
Video(VIDEO_PATH, embed=True)
