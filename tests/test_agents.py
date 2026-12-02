import unittest

from autoscaler.agents import STRATEGIES, FixedPolicy, RLAgent, ThresholdPolicy, strategy_target
from autoscaler.runner import evaluate, summarise, train

SEEDS = range(300000, 300100)


class TestAgents(unittest.TestCase):
    def test_strategy_targets(self):
        obs = {"workers": 4, "pending": 0, "backlog": 20.0, "steps_left": 30}
        s = {x[0]: x for x in STRATEGIES}
        self.assertEqual(strategy_target(obs, s["hold"]), 4)
        self.assertEqual(strategy_target(obs, s["brisk"]), 10)   # 20 backlog / 2 steps
        self.assertEqual(strategy_target(obs, s["rush"]), 16)    # capped

    def test_reactive_beats_small_fixed(self):
        self.assertLess(summarise(evaluate(ThresholdPolicy(2), SEEDS))["sla_miss_rate"],
                        summarise(evaluate(FixedPolicy(4), SEEDS))["sla_miss_rate"])

    def test_untrained_agent_acts_like_reactive(self):
        # warm start -> unseen states default to "brisk" = ThresholdPolicy(2)
        ag = RLAgent()
        ag.epsilon = 0.0
        self.assertAlmostEqual(summarise(evaluate(ag, SEEDS))["avg_reward"],
                               summarise(evaluate(ThresholdPolicy(2), SEEDS))["avg_reward"], places=6)

    def test_short_training(self):
        ag, _ = train(episodes=5000, seed=1)
        got = summarise(evaluate(ag, SEEDS))
        self.assertGreater(got["avg_reward"], summarise(evaluate(FixedPolicy(10), SEEDS))["avg_reward"])
        self.assertLess(got["sla_miss_rate"], 0.15)


if __name__ == "__main__":
    unittest.main()
