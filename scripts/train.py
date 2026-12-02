# trains the agent and saves results/q_table.pkl (+ a training curve)
# 120k episodes ~ 3 min on my laptop
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from autoscaler.runner import train  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=120000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

out = ROOT / "results"
out.mkdir(exist_ok=True)
t0 = time.perf_counter()
agent, hist = train(args.episodes, seed=args.seed, log_every=max(1, args.episodes // 10))
agent.save(out / "q_table.pkl")
print(f"done, {args.episodes:,} episodes in {time.perf_counter() - t0:.0f}s")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit()
w = max(1, args.episodes // 100)
smooth = np.convolve(hist, np.ones(w) / w, mode="valid")  # moving avg, raw curve is way too noisy
plt.figure(figsize=(8, 4))
plt.plot(smooth)
plt.xlabel("episode (1 simulated day)")
plt.ylabel(f"reward ({w}-episode avg)")
plt.title("training curve")
plt.tight_layout()
plt.savefig(out / "training_curve.png", dpi=120)
