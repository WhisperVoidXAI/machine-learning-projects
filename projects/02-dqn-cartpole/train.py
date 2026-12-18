"""Train a Deep Q-Network to balance the pole in Gymnasium's CartPole-v1.

Every ``--eval-every`` episodes the greedy policy (no exploration) is evaluated on 10 fresh
episodes; the best checkpoint is kept and training stops once it averages >= 475 (the maximum
is 500), the usual "solved" threshold for CartPole-v1.

    python train.py                     # up to 600 episodes (a few minutes on a CPU)
    python train.py --episodes 20       # quick check
    python evaluate.py --render         # watch the trained agent
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gymnasium as gym
import numpy as np
import torch
from dqn import DQNAgent, DQNConfig

from shared.plotting import plt, save

HERE = Path(__file__).resolve().parent
SOLVED_SCORE = 475


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def evaluate_greedy(agent: DQNAgent, episodes: int = 10, seed: int = 10_000) -> float:
    env = gym.make("CartPole-v1")
    returns = []
    for i in range(episodes):
        state, _ = env.reset(seed=seed + i)
        done, total = False, 0.0
        while not done:
            state, reward, terminated, truncated, _ = env.step(agent.act(state, greedy=True))
            total, done = total + reward, terminated or truncated
        returns.append(total)
    env.close()
    return float(np.mean(returns))


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    env = gym.make("CartPole-v1")
    agent = DQNAgent(env.observation_space.shape[0], env.action_space.n, DQNConfig())
    returns: list[float] = []
    evals: list[tuple[int, float]] = []
    best_eval, start = -np.inf, time.perf_counter()

    for episode in range(1, args.episodes + 1):
        state, _ = env.reset(seed=args.seed + episode)
        done, total = False, 0.0
        while not done:
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            agent.step(state, action, reward, next_state, float(terminated))
            state, total, done = next_state, total + reward, terminated or truncated
        returns.append(total)

        avg = float(np.mean(returns[-100:]))
        if episode % 10 == 0 or episode == 1:
            print(f"episode {episode:>4} | return {total:5.0f} | avg(100) {avg:6.1f} | eps {agent.epsilon:.3f} "
                  f"| steps {agent.steps}")  # fmt: skip
        if episode % args.eval_every == 0 and agent.steps > agent.cfg.learning_starts:
            score = evaluate_greedy(agent)
            evals.append((episode, score))
            print(f"  greedy evaluation: {score:.1f}")
            if score > best_eval:
                best_eval = score
                agent.save(out / "dqn_cartpole.pt")
            if score >= SOLVED_SCORE:
                print(f"solved after {episode} episodes (greedy average return {score:.1f})")
                break
    env.close()

    if not evals:  # very short runs: still save something usable
        agent.save(out / "dqn_cartpole.pt")
    best_eval = best_eval if evals else None
    summary = {
        "episodes": len(returns),
        "env_steps": agent.steps,
        "best_greedy_eval_return": best_eval,
        "solved": best_eval is not None and best_eval >= SOLVED_SCORE,
        "train_seconds": round(time.perf_counter() - start, 1),
    }
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(returns, alpha=0.35, label="episode return")
    ax.plot([np.mean(returns[max(0, i - 99) : i + 1]) for i in range(len(returns))], label="average of last 100")
    if evals:
        ax.plot(*zip(*evals, strict=True), "o", color="tab:red", label="greedy evaluation")
    ax.axhline(SOLVED_SCORE, color="tab:green", ls="--", label=f"solved ({SOLVED_SCORE})")
    ax.set(xlabel="episode", ylabel="return", title="DQN on CartPole-v1")
    ax.legend()
    ax.grid(alpha=0.3)
    save(fig, out / "training_rewards.png")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
