"""Run the trained DQN agent greedily (no exploration) and report its returns.

python evaluate.py                 # 10 episodes, prints returns
python evaluate.py --render        # watch it play in a window
"""

from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from dqn import DQNAgent

HERE = Path(__file__).resolve().parent


def main(argv: list[str] | None = None) -> list[float]:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=HERE / "results" / "dqn_cartpole.pt")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args(argv)

    env = gym.make("CartPole-v1", render_mode="human" if args.render else None)
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n)
    agent.load(args.model)
    returns = []
    for episode in range(args.episodes):
        state, _ = env.reset(seed=10_000 + episode)
        done, total = False, 0.0
        while not done:
            state, reward, terminated, truncated, _ = env.step(agent.act(state, greedy=True))
            total += reward
            done = terminated or truncated
        returns.append(total)
        print(f"episode {episode + 1}: return {total:.0f}")
    env.close()
    print(f"mean return {np.mean(returns):.1f} ± {np.std(returns):.1f} (max 500)")
    return returns


if __name__ == "__main__":
    main()
