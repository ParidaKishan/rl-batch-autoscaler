import numpy as np

from .agents import RLAgent
from .env import PipelineEnv


# monte carlo control - update from the actual end of day return.
# tried q-learning first, it was unstable (hidden surge/flaky days mess up bootstrapping)
def train(episodes=120000, seed=0, eps_end=0.05, log_every=0):
    env = PipelineEnv(seed=seed)
    agent = RLAgent(seed=seed)
    history = []
    for ep in range(episodes):
        agent.epsilon = max(eps_end, 1.0 - ep / (0.7 * episodes))
        agent.reset()
        obs, done, trajectory = env.reset(), False, []
        while not done:
            s = agent.state(obs)
            a = agent.choose(s, explore=True)
            obs, r, done, _ = env.step(agent.to_action(obs, a))
            trajectory.append((s, a, r))
        agent.learn_episode(trajectory)
        history.append(sum(r for _, _, r in trajectory))
        if log_every and (ep + 1) % log_every == 0:
            print(f"episode {ep + 1:>7}  eps={agent.epsilon:.2f}  "
                  f"avg reward (last {log_every}) = {np.mean(history[-log_every:]):.1f}")
    agent.epsilon = 0.0
    return agent, history


def evaluate(policy, seeds):
    rows = []
    for seed in seeds:
        env = PipelineEnv(seed=seed)
        if hasattr(policy, "reset"):
            policy.reset()
        obs, done, total = env.reset(), False, 0.0
        while not done:
            obs, r, done, info = env.step(policy.act(obs))
            total += r
        rows.append({"reward": total, "sla_missed": info["sla_missed"],
                     "worker_cost": info["worker_cost"], "unprocessed": info["unprocessed"],
                     "surge": env.surge, "flaky": env.fail_rate > 0.1})
    return rows


def summarise(rows):
    return {
        "avg_reward": float(np.mean([r["reward"] for r in rows])),
        "sla_miss_rate": float(np.mean([r["sla_missed"] for r in rows])),
        "avg_worker_cost": float(np.mean([r["worker_cost"] for r in rows])),
        "avg_unprocessed": float(np.mean([r["unprocessed"] for r in rows])),
    }
