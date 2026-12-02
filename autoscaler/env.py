# simulated batch pipeline, 1 episode = 1 day = 48 half-hour steps
# agent picks +-workers each step. costs money per worker (price depends on time of day),
# small penalty for backlog waiting, BIG penalty for anything left at the deadline
# agent can't see if today is a surge / flaky day - has to infer it
from dataclasses import dataclass

import numpy as np

ACTIONS = (-2, -1, 0, 1, 2)


@dataclass
class EnvConfig:
    steps: int = 48
    cutoff_steps: int = 4           # no new work in the last N steps before the deadline
    min_workers: int = 1
    max_workers: int = 16
    start_workers: int = 2
    base_jobs: float = 1.2          # mean jobs per step at the quietest time of day
    peak_boost: float = 2.0         # mid-day volume multiplier on top of the base
    surge_prob: float = 0.25        # chance a day is a surge day
    surge_mult: float = 1.9
    flaky_prob: float = 0.25        # chance a day has a flaky upstream
    fail_normal: float = 0.03       # share of work lost to failures on normal days
    fail_flaky: float = 0.20
    worker_cost: float = 1.0        # cost per worker per step
    backlog_cost: float = 0.05      # penalty per unit of waiting work per step
    sla_penalty: float = 6.0        # penalty per unit still unprocessed at the deadline
    # Time-of-use price per worker-step: (first step of the period, price multiplier)
    # (start step, price) - steps are half hours, so 18 = 9am, 34 = 5pm
    price_schedule: tuple = ((0, 0.6), (12, 1.0), (18, 1.6), (34, 0.7))


def price_at(t, schedule):
    price = schedule[0][1]
    for start, value in schedule:
        if t >= start:
            price = value
    return price


class PipelineEnv:
    def __init__(self, config=None, seed=None):
        self.config = config or EnvConfig()
        self.rng = np.random.default_rng(seed)

    def reset(self):
        c = self.config
        self.t = 0
        self.workers = c.start_workers
        self.pending = 0                       # workers starting up, active next step
        self.backlog = 0.0
        self.surge = self.rng.random() < c.surge_prob
        self.fail_rate = c.fail_flaky if self.rng.random() < c.flaky_prob else c.fail_normal
        self.last_arrival = 0.0
        self.last_fail_share = 0.0
        self.total_arrived = 0.0
        self.total_cost = 0.0
        return self.observe()

    def _arrival_rate(self, t):
        c = self.config
        day_curve = 1 + c.peak_boost * np.exp(-((t - c.steps * 0.55) ** 2) / (2 * (c.steps * 0.15) ** 2))
        return c.base_jobs * day_curve * (c.surge_mult if self.surge else 1.0)

    def observe(self):
        return {
            "t": self.t,
            "steps_left": self.config.steps - self.t,
            "workers": self.workers,
            "pending": self.pending,
            "backlog": self.backlog,
            "last_arrival": self.last_arrival,
            "last_fail_share": self.last_fail_share,
            "price": price_at(min(self.t, self.config.steps - 1), self.config.price_schedule),
        }

    def step(self, action_index):
        c = self.config
        # Workers that were starting up are now active; the action schedules the next change.
        self.workers = min(c.max_workers, self.workers + self.pending)
        delta = ACTIONS[action_index]
        if delta < 0:
            self.workers = max(c.min_workers, self.workers + delta)
            self.pending = 0
        else:
            self.pending = min(delta, c.max_workers - self.workers)

        open_for_ingest = self.t < c.steps - c.cutoff_steps
        jobs = self.rng.poisson(self._arrival_rate(self.t)) if open_for_ingest else 0
        arrived = float(self.rng.gamma(2.0, 1.0, size=jobs).sum()) if jobs else 0.0
        self.backlog += arrived
        self.total_arrived += arrived

        failed = self.rng.binomial(self.workers, self.fail_rate)
        capacity = self.workers - failed
        processed = min(self.backlog, capacity)
        self.backlog -= processed

        price = price_at(self.t, c.price_schedule)
        cost = c.worker_cost * price * (self.workers + self.pending)  # starting workers billed too
        self.total_cost += cost
        reward = -(cost + c.backlog_cost * self.backlog)

        self.last_arrival = arrived
        self.last_fail_share = failed / self.workers
        self.t += 1
        done = self.t >= c.steps
        info = {}
        if done:
            reward -= c.sla_penalty * self.backlog
            info = {
                "sla_missed": self.backlog > 1.0,
                "unprocessed": self.backlog,
                "worker_cost": self.total_cost,
                "arrived": self.total_arrived,
            }
        return self.observe(), reward, done, info
