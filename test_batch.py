"""Daily batch publication, model validation, and delayed settlement tests."""

import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from fraudrisk import batch, core


class DailyBatchTests(unittest.TestCase):
    day = pd.Timestamp("2018-05-06")

    def setUp(self):
        temp = TemporaryDirectory(dir=batch.ROOT)
        self.addCleanup(temp.cleanup)
        self.store = Path(temp.name)
        records = []
        for index, day in enumerate(pd.date_range("2018-04-01", self.day)):
            for offset, labels in enumerate(((0, 1), (1, 0))):
                fraud, terminal = labels
                records.append((2 * index + offset, day + pd.Timedelta(hours=offset),
                                2 * index + offset, terminal, float(index + offset), fraud))
        # The last card has two transactions and the highest-ranked one is legitimate.
        records.append((1000, self.day + pd.Timedelta(hours=23), 71, 0, 1000.0, 0))
        self.data = pd.DataFrame(records, columns=[*core.EVENT_COLUMNS, "TX_FRAUD"])
        snapshot = {"revision": "synthetic", "sha256": "synthetic"}
        self.enterContext(patch.object(batch, "_input_snapshot", return_value=snapshot))
        self.load = self.enterContext(patch.object(core, "load_data", side_effect=self.load_data))

    def load_data(self, cache, end):
        return self.data.loc[self.data.TX_DATETIME.lt(end)].copy()

    def train(self, strategy="R0"):
        return batch.train_command(self.day, strategy=strategy, store=self.store)

    def score(self, model_id):
        return batch.score_command(self.day, model_id, store=self.store)

    def evaluate(self, run_id, as_of):
        return batch.evaluate_command(run_id, as_of, store=self.store)

    def test_failed_publish_retry_and_reuse(self):
        train = self.train()
        self.assertTrue(self.train()["reused"])
        model_id = train["model_id"]
        with patch.object(batch, "_commit", side_effect=OSError("write interrupted")):
            with self.assertRaisesRegex(OSError, "write interrupted"):
                self.score(model_id)
        self.assertEqual(list((self.store / "runs").iterdir()), [])

        result = self.score(model_id)
        self.assertFalse(result["reused"])
        queue_file = self.store / "runs" / result["run_id"] / "review_queue.csv"
        before = queue_file.read_bytes()
        again = self.score(model_id)
        self.assertTrue(again["reused"])
        self.assertEqual(result["run_id"], again["run_id"])
        self.assertEqual(before, queue_file.read_bytes())

    def test_simultaneous_publish_reuses_complete_run(self):
        model_id = self.train()["model_id"]

        def concurrent_winner(staging, target):
            shutil.copytree(staging, target)
            raise FileExistsError("another process won")

        with patch.object(batch, "_commit", side_effect=concurrent_winner):
            result = self.score(model_id)
        self.assertTrue(result["reused"])
        self.assertEqual(len(list((self.store / "runs").iterdir())), 1)

    def test_pending_daily_settlement_and_eligible_card_hits(self):
        run = self.score(self.train()["model_id"])
        self.load.reset_mock()
        pending = self.evaluate(run["run_id"], self.day + core.DELAY)
        self.assertEqual(pending["status"], "pending")
        self.assertIsNone(pending["fraud_cards_hit"])
        self.load.assert_not_called()
        settled = self.evaluate(run["run_id"], self.day + core.DELAY + core.DAY)
        self.assertEqual(settled["status"], "settled")
        self.assertEqual(settled["fraud_cards_hit"], 1)
        self.assertEqual(settled["eligible_fraud_cards"], 1)
        self.assertEqual(settled["eligible_cards"], 2)
        self.assertEqual(settled["card_precision_at_100"], 0.5)

    def test_batch_queue_equals_fitted_replay(self):
        model_id = self.train("R1")["model_id"]
        result = self.score(model_id)
        train_data = self.load_data(None, self.day - core.DELAY)
        model, _, _ = core.train_model(train_data, self.day, "R1")
        expected, expected_count = core.score_day(self.data, self.day, "R1", model)
        run_dir = self.store / "runs" / result["run_id"]
        actual = pd.read_csv(run_dir / "review_queue.csv", float_precision="round_trip")
        expected["date"] = expected.date.dt.strftime("%Y-%m-%d")
        pd.testing.assert_frame_equal(
            expected.reset_index(drop=True), actual.drop(columns="model_id"), check_exact=True
        )
        self.assertEqual(result["eligible_cards"], expected_count)

    def test_default_selection_obeys_cutoff_and_records_verified_digest(self):
        experiments = batch.experiments
        config = {"selection": "test configuration"}
        selection_path = self.store / "forward" / "selection.json"
        with (
            patch.object(experiments, "configuration", return_value=config),
            patch.object(experiments, "frozen_selection", return_value=("R0", "verified")) as freeze,
        ):
            with self.assertRaisesRegex(ValueError, "Frozen selection is available"):
                batch.train_command(self.day, selection=selection_path, store=self.store)
            freeze.assert_not_called()
            model = batch.train_command(experiments.SELECTION_AS_OF, selection=selection_path,
                                        store=self.store)
            freeze.assert_called_once_with(selection_path.parent, config)
        self.assertEqual(model["inputs"]["selection_sha256"], "verified")

    def test_rejects_invalid_model_metadata_before_deserializing(self):
        model_id = self.train("R1")["model_id"]
        path = self.store / "models" / model_id / "metadata.json"
        metadata = json.loads(path.read_bytes())
        metadata["inputs"]["feature_order"].reverse()
        path.write_text(json.dumps(metadata), encoding="utf-8")
        with patch.object(batch.joblib, "load") as read_model:
            with self.assertRaisesRegex(ValueError, "Invalid model metadata"):
                self.score(model_id)
            read_model.assert_not_called()

    def test_rejects_queue_corruption(self):
        result = self.score(self.train()["model_id"])
        path = self.store / "runs" / result["run_id"] / "review_queue.csv"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Queue checksum mismatch"):
            self.evaluate(result["run_id"], self.day)


if __name__ == "__main__":
    unittest.main()
