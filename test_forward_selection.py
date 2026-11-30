"""Check development selection and the frozen evidence binding."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fraudrisk import experiments


class ForwardSelectionTests(unittest.TestCase):
    def test_tied_mean_uses_simplest_strategy(self):
        totals = {
            strategy: {"mean_daily_fraud_cards_hit": hits}
            for strategy, hits in zip(("R0", "R1", "R2", "R3"), (0.25, 0.5, 0.5, 0.25))
        }
        self.assertEqual(experiments.select_strategy(totals), "R1")

    def test_final_rejects_modified_development_evidence(self):
        with TemporaryDirectory() as scratch:
            output = Path(scratch)
            development = output / "development"
            development.mkdir()
            totals = {
                strategy: {"mean_daily_fraud_cards_hit": hits}
                for strategy, hits in zip(("R0", "R1", "R2", "R3"), (1, 2, 3, 2))
            }
            config = {"selection_rule": "Maximum development mean with complexity tie-break"}
            for name in experiments.ARTIFACTS:
                (development / name).write_text("{}\n", encoding="utf-8")
            summary = {"combined": {"strategies": totals}}
            (development / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
            selection = experiments.selection_payload(output, config, totals)
            experiments.write_json(output / "selection.json", selection)
            strategy, _ = experiments.frozen_selection(output, config)
            self.assertEqual(strategy, "R2")
            (development / "review_queue.csv").write_text("changed\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "disagrees with development evidence"):
                experiments.frozen_selection(output, config)


if __name__ == "__main__":
    unittest.main()
