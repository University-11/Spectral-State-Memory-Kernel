import unittest

from spectral_state_memory.memory import information_gain, memory_write_decision, should_write_to_memory


class MemoryWritePolicyTest(unittest.TestCase):
    def test_writes_when_memory_reduces_nll_more_than_threshold(self) -> None:
        self.assertTrue(should_write_to_memory(base_nll=3.2, base_mem_nll=2.5, tau=0.5))

    def test_does_not_write_when_gain_is_equal_to_threshold(self) -> None:
        self.assertFalse(should_write_to_memory(base_nll=3.0, base_mem_nll=2.5, tau=0.5))

    def test_does_not_write_when_memory_makes_prediction_worse(self) -> None:
        decision = memory_write_decision(base_nll=2.0, base_mem_nll=2.4, tau=0.0)

        self.assertFalse(decision.should_write)
        self.assertAlmostEqual(decision.information_gain, -0.4)

    def test_information_gain_is_base_minus_memory_augmented_nll(self) -> None:
        self.assertAlmostEqual(information_gain(4.0, 1.25), 2.75)

    def test_rejects_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            should_write_to_memory(float("nan"), 1.0)
        with self.assertRaises(ValueError):
            should_write_to_memory(1.0, float("inf"))
        with self.assertRaises(ValueError):
            should_write_to_memory(1.0, 0.5, tau=-0.1)


if __name__ == "__main__":
    unittest.main()
