import json
from pathlib import Path
import unittest

import numpy as np

from src.data import CONTEXTS, load_preferences
from src.language import (
    family_interval,
    fit_uniform_mixture,
    initial_belief,
    make_language_scenario,
    observation_distributions,
    run_language_session,
)
from src.model import Config, PreferencePOMDP

ROOT = Path(__file__).resolve().parents[1]


class LanguageTests(unittest.TestCase):
    def test_family_split_and_class_balance(self):
        rows = [
            json.loads(line)
            for line in (ROOT / "data/language_requests.jsonl").read_text().splitlines()
        ]
        self.assertEqual(len({row["request"] for row in rows}), 180)
        self.assertEqual(len({row["id"] for row in rows}), 180)
        for family in {row["family"] for row in rows}:
            variants = [row for row in rows if row["family"] == family]
            self.assertEqual(len(variants), 3)
            self.assertEqual(len({row["split"] for row in variants}), 1)
            self.assertEqual(len({row["context"] for row in variants}), 1)
        for context in CONTEXTS:
            self.assertEqual(
                sum(
                    row["context"] == context and row["split"] == "validation"
                    for row in rows
                ),
                12,
            )
            self.assertEqual(
                sum(
                    row["context"] == context and row["split"] == "test" for row in rows
                ),
                48,
            )

    def test_text_and_identity_combine_without_activity_cue(self):
        model = PreferencePOMDP(load_preferences(), Config())
        text = np.array([0.15, 0.25, 0.60])
        belief = initial_belief(model, text, 0, 2)
        user = np.array([0.8 * 0.15, 0.1 * 0.15, 0.1 * 0.7])
        user /= user.sum()
        np.testing.assert_allclose(model.user_context(belief), np.outer(user, text))

    def test_calibration_ignores_test_labels_and_probabilities(self):
        rows = [
            {"id": "a", "split": "validation", "context": "leisure"},
            {"id": "b", "split": "test", "context": "ordinary_work"},
        ]
        probabilities = {
            "a": np.array([0.9, 0.05, 0.05]),
            "b": np.array([0.99, 0.005, 0.005]),
        }
        first = fit_uniform_mixture(rows, probabilities, [0, 0.5, 1])
        rows[1]["context"] = "intensive_work"
        probabilities["b"] = np.array([0.2, 0.3, 0.5])
        self.assertEqual(first, fit_uniform_mixture(rows, probabilities, [0, 0.5, 1]))
        self.assertEqual(first["selected_uniform_weight"], 1)

    def test_uncertain_inputs_keep_alternative_states_possible(self):
        distributions = observation_distributions(
            np.array([0.6, 0.3, 0.1]), 2, 0.25, 0.98
        )
        np.testing.assert_allclose(
            distributions["calibrated_probabilities"],
            [0.533333333333, 0.308333333333, 0.158333333333],
        )
        np.testing.assert_allclose(distributions["point_label"], [0.98, 0.01, 0.01])
        np.testing.assert_array_equal(distributions["gold_context"], [0, 0, 1])
        for probabilities in distributions.values():
            self.assertAlmostEqual(probabilities.sum(), 1)

    def test_perfect_information_return_matches_manual_accounting(self):
        model = PreferencePOMDP(
            load_preferences(), Config(speaker_accuracy=1, location_accuracy=1)
        )
        scenario = make_language_scenario(model, 7, 0, 0, 0, 0, 8)
        scenario["initial"] = int((1 - scenario["theta"]) @ model.bit_weights)
        outcome = run_language_session(
            model, scenario, np.array([1, 0, 0]), "gold_context", 8
        )
        expected = -sum(
            model.config.gamma**step * (3 - step + 0.25) for step in range(4)
        )
        self.assertAlmostEqual(outcome["discounted_reward"], expected)
        self.assertAlmostEqual(outcome["mean_mismatch"], 6 / 32)
        self.assertEqual(outcome["clarifications"], 0)
        self.assertEqual(outcome["wrong_switches"], 0)

    def test_shared_scenario_and_prefix_answers_are_reproducible(self):
        model = PreferencePOMDP(load_preferences(), Config())
        first = make_language_scenario(model, 12, 4, 1, 2, 3, 8)
        second = make_language_scenario(model, 12, 4, 1, 2, 3, 16)
        for key in ("initial", "speaker", "location"):
            self.assertEqual(first[key], second[key])
        for action in model.questions:
            self.assertEqual(first["answers"][action], second["answers"][action][:8])

    def test_paired_constant_difference_has_zero_interval_width(self):
        result = family_interval(np.ones(6) * 2.5, [0, 0, 1, 1, 2, 2], 8, 500)
        self.assertEqual(result["mean"], 2.5)
        np.testing.assert_allclose(result["ci95"], [2.5, 2.5])


if __name__ == "__main__":
    unittest.main()
