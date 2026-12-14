"""Независимые проверки DP и beam search через полный перебор путей."""
import random
import unittest
from collections import defaultdict

from scripts.ctc_core import enumerate_paths, sum_transcript_probability
from scripts.ctc_decode import prefix_beam_decode
from scripts.ctc_forward import forward_table, transcript_probability


def random_emissions(rng, frames, alphabet):
    rows = []
    for _ in range(frames):
        weights = [rng.randint(1, 9) for _ in alphabet]
        total = sum(weights)
        rows.append({symbol: weight / total for symbol, weight in zip(alphabet, weights)})
    return rows


class ExhaustiveCrossChecks(unittest.TestCase):
    def test_forward_matches_enumeration_on_random_inputs(self):
        rng = random.Random(41)
        alphabet = ['blank', 'a', 'b']
        targets = ('', 'a', 'b', 'aa', 'ab', 'ba', 'bb')
        for case in range(20):
            emissions = random_emissions(rng, rng.randint(1, 4), alphabet)
            paths = enumerate_paths(emissions, alphabet)
            for target in targets:
                with self.subTest(case=case, frames=len(emissions), target=target):
                    exhaustive = sum_transcript_probability(paths, target)
                    dynamic = transcript_probability(forward_table(emissions, target))
                    self.assertAlmostEqual(dynamic, exhaustive, places=12)

    def test_unpruned_beam_matches_enumeration_on_random_inputs(self):
        rng = random.Random(73)
        alphabet = ['blank', 'a', 'b']
        for case in range(20):
            emissions = random_emissions(rng, rng.randint(1, 4), alphabet)
            expected = defaultdict(float)
            for record in enumerate_paths(emissions, alphabet):
                expected[record['transcript']] += record['probability']
            _, ledger = prefix_beam_decode(emissions, alphabet, 1000)
            actual = dict(ledger)
            with self.subTest(case=case, frames=len(emissions)):
                self.assertAlmostEqual(sum(expected.values()), 1.0, places=12)
                for transcript, probability in expected.items():
                    self.assertAlmostEqual(actual[transcript], probability, places=12)


if __name__ == '__main__':
    unittest.main()
