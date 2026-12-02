# results - 1000 held-out days

| policy | avg reward | SLA miss rate | avg cost | cost vs reactive |
|---|---|---|---|---|
| Fixed 10 workers | -507.4 | 8.6% | 478.8 | +44.5% |
| Reactive autoscaler (clear backlog in 2 steps) | -359.6 | 1.7% | 331.3 | +0.0% |
| Hand-written price-aware rule | -348.4 | 1.5% | 299.7 | -9.5% |
| RL agent | -353.7 | 2.0% | 309.9 | -6.5% |

## by day type (RL vs reactive)

| day | n | reactive miss | RL miss | reactive cost | RL cost |
|---|---|---|---|---|---|
| normal | 586 | 0.2% | 0.5% | 269.9 | 248.8 |
| surge | 176 | 0.0% | 0.0% | 481.2 | 455.8 |
| flaky | 178 | 7.9% | 6.2% | 312.2 | 292.1 |
| surge + flaky | 60 | 3.3% | 10.0% | 548.1 | 531.0 |
