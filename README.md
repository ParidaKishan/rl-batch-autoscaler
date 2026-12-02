# rl-batch-autoscaler

RL agent that decides how many workers a daily batch pipeline should run, half hour by half hour, so it hits the deadline without wasting money.

The sim: data peaks mid-day, ~1 in 4 days is a surge (about 2x data), ~1 in 4 has a flaky upstream (20% of tasks fail and retry), new workers take a step to start, and compute has time-of-use pricing (0.6x at night, 1.6x during business hours, 0.7x in the evening). The agent can't see if it's a surge or flaky day.

## results (1,000 held-out days)

| policy | SLA misses | cost vs reactive |
|---|---|---|
| fixed 10 workers | 8.6% | +44.5% |
| reactive autoscaler | 1.7% | - |
| **RL agent** | 2.0% | **-6.5%** |
| hand-written price-aware rule | 1.5% | -9.5% |

The RL agent figured out by itself to run lean during the expensive hours and catch up after 5pm (see `results/workers_by_hour.png`).

Honestly though, a simple hand-written rule does a bit better. Once you know where the savings are, two lines of code get them. The interesting part is that the agent found it without being told.

## what didn't work
1. raw +-workers actions with Q-learning: lost to the reactive autoscaler
2. strategy actions with Q-learning: unstable. Hidden day types break the bootstrapped estimates
3. Monte Carlo control (learn from the real end-of-day result): stable, that's what's here
4. also, with flat pricing nothing beat the reactive rule. That's why I added time-of-use pricing

## run

```
pip install -r requirements.txt
python scripts/train.py        # ~3 min
python scripts/evaluate.py
python -m unittest discover tests
```

## paper

wrote up the method and results as a short paper: [docs/paper.pdf](docs/paper.pdf)
