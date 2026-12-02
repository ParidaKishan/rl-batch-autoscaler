import unittest

from autoscaler.env import ACTIONS, EnvConfig, PipelineEnv, price_at

HOLD, UP2, DOWN2 = ACTIONS.index(0), ACTIONS.index(2), ACTIONS.index(-2)


class TestEnv(unittest.TestCase):
    def test_cold_start(self):
        # +2 workers -> they show up as pending, active one step later
        env = PipelineEnv(seed=1)
        env.reset()
        obs, *_ = env.step(UP2)
        self.assertEqual((obs["workers"], obs["pending"]), (2, 2))
        obs, *_ = env.step(HOLD)
        self.assertEqual((obs["workers"], obs["pending"]), (4, 0))

    def test_bounds(self):
        env = PipelineEnv(seed=2)
        obs = env.reset()
        for _ in range(20):
            obs, *_ = env.step(UP2)
        self.assertLessEqual(obs["workers"] + obs["pending"], 16)
        for _ in range(20):
            obs, *_ = env.step(DOWN2)
        self.assertEqual(obs["workers"], 1)

    def test_cutoff(self):
        cfg = EnvConfig()
        env = PipelineEnv(seed=3)
        env.reset()
        for t in range(cfg.steps):
            obs, _, done, _ = env.step(HOLD)
            if t >= cfg.steps - cfg.cutoff_steps:
                self.assertEqual(obs["last_arrival"], 0.0)
        self.assertTrue(done)

    def test_sla_miss(self):
        env = PipelineEnv(seed=4)
        env.reset()
        done = False
        while not done:
            _, _, done, info = env.step(DOWN2)   # starve it
        self.assertTrue(info["sla_missed"])

    def test_prices(self):
        p = EnvConfig().price_schedule
        self.assertEqual([price_at(t, p) for t in (0, 20, 40)], [0.6, 1.6, 0.7])

    def test_seeded(self):
        a, b = PipelineEnv(seed=9), PipelineEnv(seed=9)
        a.reset(), b.reset()
        for _ in range(10):
            self.assertEqual(a.step(HOLD)[0], b.step(HOLD)[0])


if __name__ == "__main__":
    unittest.main()
