"""
unit1.py — PPO on LunarLander-v3: train, save, evaluate and replay.

Usage:
    conda activate cuda_pt
    python unit1.py
"""


# %% Imports
import os

import gymnasium as gym
import imageio.v2 as imageio
from IPython.display import Video
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor


# %% Config
ENV_ID          = "LunarLander-v3"
MODEL_NAME      = "ppo-LunarLander-v3"
VIDEO_PATH      = "videos/ppo-LunarLander-v3.mp4"
N_ENVS          = 16
TOTAL_TIMESTEPS = 1_000_000
EVAL_EPISODES   = 10
VIDEO_EPISODES  = 3
VIDEO_FPS       = 50
UPLOAD_TO_HUB   = False


# %% Model
env   = make_vec_env(ENV_ID, n_envs=N_ENVS)
model = PPO(
    policy      = "MlpPolicy",
    env         = env,
    n_steps     = 1024,
    batch_size  = 64,
    n_epochs    = 4,
    gamma       = 0.999,
    gae_lambda  = 0.98,
    ent_coef    = 0.01,
    device      = "cpu",
    verbose     = 1,
)


# %% Train
model.learn(total_timesteps=TOTAL_TIMESTEPS)


# %% Save
model.save(MODEL_NAME)
print(f"saved {MODEL_NAME}.zip")


# %% Evaluate
eval_env = Monitor(gym.make(ENV_ID))
mean_reward, std_reward = evaluate_policy(model, eval_env, n_eval_episodes=EVAL_EPISODES, deterministic=True)
print(f"mean_reward={mean_reward:.2f} +/- {std_reward:.2f}")


# %% Video
def record_video(model: PPO, path: str, episodes: int, fps: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    env    = gym.make(ENV_ID, render_mode="rgb_array")
    frames = []
    for _ in range(episodes):
        obs, _ = env.reset()
        done   = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            frames.append(env.render())
            done = terminated or truncated
    env.close()
    imageio.mimsave(path, frames, fps=fps)


record_video(model, VIDEO_PATH, VIDEO_EPISODES, VIDEO_FPS)
print(f"video saved to {VIDEO_PATH}")
Video(VIDEO_PATH, embed=True, html_attributes="controls autoplay loop")


# %% Upload
if UPLOAD_TO_HUB:
    from huggingface_hub import HfApi, login, whoami

    try:
        user = whoami()["name"]
    except Exception:
        login()
        user = whoami()["name"]

    REPO_ID = f"{user}/{MODEL_NAME}"
    CARD    = f"""---
library_name: stable-baselines3
tags:
- {ENV_ID}
- deep-reinforcement-learning
- reinforcement-learning
- stable-baselines3
model-index:
- name: PPO
  results:
  - task:
      type: reinforcement-learning
      name: reinforcement-learning
    dataset:
      name: {ENV_ID}
      type: {ENV_ID}
    metrics:
    - type: mean_reward
      value: {mean_reward:.2f} +/- {std_reward:.2f}
      name: mean_reward
      verified: false
---

# PPO agent for {ENV_ID}

Trained with Stable-Baselines3 for {TOTAL_TIMESTEPS:,} timesteps. Evaluation over {EVAL_EPISODES} episodes, deterministic: {mean_reward:.2f} +/- {std_reward:.2f}.
"""

    api = HfApi()
    api.create_repo(REPO_ID, exist_ok=True)
    api.upload_file(path_or_fileobj=f"{MODEL_NAME}.zip", path_in_repo=f"{MODEL_NAME}.zip", repo_id=REPO_ID)
    api.upload_file(path_or_fileobj=VIDEO_PATH, path_in_repo="replay.mp4", repo_id=REPO_ID)
    api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=REPO_ID)
    print(f"https://huggingface.co/{REPO_ID}")


# %% Replay the saved model
import os

import gymnasium as gym
import imageio.v2 as imageio
from IPython.display import Video
from stable_baselines3 import PPO

ENV_ID         = "LunarLander-v3"
MODEL_NAME     = "ppo-LunarLander-v3"
VIDEO_PATH     = "videos/ppo-LunarLander-v3.mp4"
VIDEO_EPISODES = 3
VIDEO_FPS      = 50

model  = PPO.load(MODEL_NAME, device="cpu")
env    = gym.make(ENV_ID, render_mode="rgb_array")
frames = []
for _ in range(VIDEO_EPISODES):
    obs, _ = env.reset()
    done   = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        frames.append(env.render())
        done = terminated or truncated
env.close()

os.makedirs(os.path.dirname(VIDEO_PATH), exist_ok=True)
imageio.mimsave(VIDEO_PATH, frames, fps=VIDEO_FPS)
Video(VIDEO_PATH, embed=True, html_attributes="controls autoplay loop")
