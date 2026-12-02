# compare everything on 1000 days the agent never trained on (seeds 200000+)
# writes results/evaluation.md + results/workers_by_hour.png
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from autoscaler.agents import FixedPolicy, PriceAwarePolicy, RLAgent, ThresholdPolicy  # noqa: E402
from autoscaler.env import EnvConfig, PipelineEnv, price_at  # noqa: E402
from autoscaler.runner import evaluate, summarise  # noqa: E402

SEEDS = range(200000, 201000)
OUT = ROOT / "results"

agent = RLAgent().load(OUT / "q_table.pkl")
agent.epsilon = 0.0
policies = {
    "Fixed 10 workers": FixedPolicy(10),
    "Reactive autoscaler (clear backlog in 2 steps)": ThresholdPolicy(2),
    "Hand-written price-aware rule": PriceAwarePolicy(2, 6),
    "RL agent": agent,
}
res = {}
for name, pol in policies.items():
    rows = evaluate(pol, SEEDS)
    res[name] = (summarise(rows), rows)
    print(name, {k: round(v, 3) for k, v in res[name][0].items()})

base = res["Reactive autoscaler (clear backlog in 2 steps)"][0]["avg_worker_cost"]
md = ["# results - 1000 held-out days", "",
      "| policy | avg reward | SLA miss rate | avg cost | cost vs reactive |", "|---|---|---|---|---|"]
for name, (m, _) in res.items():
    md.append(f"| {name} | {m['avg_reward']:.1f} | {m['sla_miss_rate']:.1%} | "
              f"{m['avg_worker_cost']:.1f} | {(m['avg_worker_cost'] / base - 1) * 100:+.1f}% |")

# split by day type - is the agent better on some kinds of days?
md += ["", "## by day type (RL vs reactive)", "",
       "| day | n | reactive miss | RL miss | reactive cost | RL cost |", "|---|---|---|---|---|---|"]
rl, re_ = res["RL agent"][1], res["Reactive autoscaler (clear backlog in 2 steps)"][1]
day_types = {"normal": (False, False), "surge": (True, False), "flaky": (False, True), "surge + flaky": (True, True)}
for day, (surge, flaky) in day_types.items():
    idx = [i for i, r in enumerate(re_) if r["surge"] == surge and r["flaky"] == flaky]
    if not idx:
        continue
    avg = lambda rows, k: np.mean([rows[i][k] for i in idx])
    md.append(f"| {day} | {len(idx)} | {avg(re_, 'sla_missed'):.1%} | {avg(rl, 'sla_missed'):.1%} | "
              f"{avg(re_, 'worker_cost'):.1f} | {avg(rl, 'worker_cost'):.1f} |")
(OUT / "evaluation.md").write_text("\n".join(md) + "\n")
print("\n".join(md))


def avg_workers(pol, seeds):
    tot = np.zeros(EnvConfig().steps)
    for seed in seeds:
        env = PipelineEnv(seed=seed)
        if hasattr(pol, "reset"):
            pol.reset()
        obs, done = env.reset(), False
        while not done:
            obs, _, done, _ = env.step(pol.act(obs))
            tot[obs["t"] - 1] += obs["workers"] + obs["pending"]
    return tot / len(seeds)


try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit()
cfg = EnvConfig()
hours = np.arange(cfg.steps) / 2
fig, ax = plt.subplots(figsize=(9, 4.5))
for name in list(policies)[1:]:   # skip fixed, it's just a flat line
    ax.plot(hours, avg_workers(policies[name], range(200000, 200200)), label=name)
ax2 = ax.twinx()
ax2.step(hours, [price_at(t, cfg.price_schedule) for t in range(cfg.steps)], where="post",
         color="grey", linestyle="--")
ax.set_xlabel("hour of day")
ax.set_ylabel("avg workers running")
ax2.set_ylabel("price (dashed)")
ax.set_title("when each policy runs workers (200 held-out days)")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "workers_by_hour.png", dpi=120)
