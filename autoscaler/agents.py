# policies: fixed / reactive threshold / price aware rule / the RL agent
import math
import pickle
from collections import deque

import numpy as np

from .env import ACTIONS

BACKLOG_EDGES = [1, 3, 6, 10, 16, 25, 40, 60]
STEPS_LEFT_EDGES = [2, 4, 6, 10, 16, 24, 36]   # finer resolution as the deadline gets close
ARRIVAL_EDGES = [2, 4, 7, 11]
PRICE_EDGES = [0.8, 1.3]                       # cheap / normal / expensive


def _bucket(value, edges):
    for i, edge in enumerate(edges):
        if value < edge:
            return i
    return len(edges)


def _step_towards(current, target):
    best = min(range(len(ACTIONS)), key=lambda i: abs(current + ACTIONS[i] - target))
    return best


class FixedPolicy:

    def __init__(self, workers):
        self.workers = workers
        self.name = f"fixed-{workers}"

    def act(self, obs):
        return _step_towards(obs["workers"] + obs["pending"], self.workers)


class ThresholdPolicy:

    name = "reactive-threshold"

    def __init__(self, horizon=4, min_workers=1, max_workers=16):
        self.horizon = horizon
        self.min_workers = min_workers
        self.max_workers = max_workers

    def act(self, obs):
        target = math.ceil(obs["backlog"] / max(1, min(self.horizon, obs["steps_left"])))
        target = max(self.min_workers, min(self.max_workers, target))
        return _step_towards(obs["workers"] + obs["pending"], target)


# The RL agent doesn't pick raw +/- moves. Each step it picks a scaling STRATEGY, and the
# strategy turns the current backlog into a target worker count. This keeps the search space
# small and lets the agent learn WHEN each strategy pays off (quiet morning, peak, flaky day,
# the run-up to the deadline).
# first version picked raw -2..+2 moves -> way too many state/action combos, it never
# beat the simple threshold policy. picking a strategy instead worked much better
STRATEGIES = (
    ("hold", None, 0),            # keep the current pool
    ("lean", 8, 0),               # clear backlog over ~8 steps: cheapest, risky
    ("steady", 4, 0),             # clear over ~4 steps
    ("brisk", 2, 0),              # clear over ~2 steps
    ("rush", 1, 0),               # clear the backlog next step
    ("ahead", 2, 2),              # brisk + 2 spare workers ahead of expected arrivals
)
WORKER_EDGES = [2, 4, 6, 8, 11, 14]
DEFAULT_STRATEGY = 3  # "brisk": same rule as the best reactive autoscaler


def strategy_target(obs, strategy, max_workers=16):
    _, horizon, extra = strategy
    current = obs["workers"] + obs["pending"]
    if horizon is None:
        return current
    target = math.ceil(obs["backlog"] / max(1, min(horizon, obs["steps_left"]))) + extra
    return max(1, min(max_workers, target))


class PriceAwarePolicy(ThresholdPolicy):

    name = "price-aware-rule"

    def __init__(self, horizon_cheap=2, horizon_expensive=8, expensive_at=1.3, **kw):
        super().__init__(horizon=horizon_cheap, **kw)
        self.horizon_cheap, self.horizon_expensive = horizon_cheap, horizon_expensive
        self.expensive_at = expensive_at

    def act(self, obs):
        self.horizon = self.horizon_expensive if obs["price"] >= self.expensive_at else self.horizon_cheap
        return super().act(obs)


class RLAgent:

    name = "rl-agent"

    def __init__(self, max_workers=16, alpha=0.02, epsilon=1.0, seed=0):
        shape = (len(BACKLOG_EDGES) + 1, len(STEPS_LEFT_EDGES) + 1, len(WORKER_EDGES) + 1,
                 len(ARRIVAL_EDGES) + 1, 2, len(PRICE_EDGES) + 1, len(STRATEGIES))
        self.q = np.zeros(shape)
        self.q[..., DEFAULT_STRATEGY] = 1e-6
        self.alpha, self.epsilon = alpha, epsilon
        self.rng = np.random.default_rng(seed)
        self.max_workers = max_workers
        self._fail_history = deque(maxlen=4)

    def reset(self):
        self._fail_history.clear()

    def state(self, obs):
        self._fail_history.append(obs["last_fail_share"])
        flaky = int(np.mean(self._fail_history) > 0.1)
        workers = obs["workers"] + obs["pending"]
        return (_bucket(obs["backlog"], BACKLOG_EDGES),
                _bucket(obs["steps_left"], STEPS_LEFT_EDGES),
                _bucket(workers, WORKER_EDGES),
                _bucket(obs["last_arrival"], ARRIVAL_EDGES), flaky,
                _bucket(obs["price"], PRICE_EDGES))

    def choose(self, state, explore=False):
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(STRATEGIES)))
        q = self.q[state]
        return int(self.rng.choice(np.flatnonzero(q == q.max())))  # random tie-break

    def to_action(self, obs, strategy_index):
        target = strategy_target(obs, STRATEGIES[strategy_index], self.max_workers)
        return _step_towards(obs["workers"] + obs["pending"], target)

    def act(self, obs):
        return self.to_action(obs, self.choose(self.state(obs)))

    def learn_episode(self, trajectory):
        ret = 0.0
        for s, a, reward in reversed(trajectory):
            ret += reward                       # reward from this step to the end of the day
            key = s + (a,)
            self.q[key] += self.alpha * (ret - self.q[key])

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.q, f)

    def load(self, path):
        with open(path, "rb") as f:
            self.q = pickle.load(f)
        return self
