from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import compare_history
import handbook_data


class ParameterizedReplayTests(unittest.TestCase):
    def test_shifted_training_window_and_one_day_scoring(self):
        dates = pd.date_range("2018-04-01", "2018-05-23")
        data = pd.DataFrame({
            "TX_DATETIME": dates,
            "TRANSACTION_ID": range(len(dates)),
            "CUSTOMER_ID": range(len(dates)),
            "TERMINAL_ID": 1,
            "TX_AMOUNT": 100.,
            "TX_FRAUD": 0,
        }).set_index("TX_DATETIME", drop=False)
        data.loc["2018-04-02", ["CUSTOMER_ID", "TX_FRAUD"]] = [101, 1]
        data.loc["2018-04-04", ["CUSTOMER_ID", "TX_AMOUNT", "TX_FRAUD"]] = [102, 10., 1]
        data.loc["2018-04-05", ["CUSTOMER_ID", "TX_AMOUNT"]] = [102, 200.]
        data.loc["2018-05-03", "TX_FRAUD"] = 1  # Label arrives exactly at the cutoff.
        data.loc["2018-05-22", "TX_FRAUD"] = 1
        data.loc["2018-05-23", "TX_FRAUD"] = 1
        eligible_id = data.loc["2018-05-22", "TRANSACTION_ID"]
        data = pd.concat([data, pd.DataFrame([
            {"TX_DATETIME": pd.Timestamp("2018-05-02 23:59"), "TRANSACTION_ID": 201,
             "CUSTOMER_ID": 103, "TERMINAL_ID": 1, "TX_AMOUNT": 100., "TX_FRAUD": 1},
            {"TX_DATETIME": pd.Timestamp("2018-05-22 12:00"), "TRANSACTION_ID": 202,
             "CUSTOMER_ID": 101, "TERMINAL_ID": 1, "TX_AMOUNT": 10000., "TX_FRAUD": 1},
        ])], ignore_index=True)

        def read_partitions(cache, *, additional_manifests, dates):
            return data.loc[data.TX_DATETIME.dt.normalize().isin(dates)].copy()

        fitted_models = []
        fit_model = compare_history.fit_model

        def capture_fitted_model(*args, **kwargs):
            result = fit_model(*args, **kwargs)
            fitted_models.append(result[0])
            return result

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "replay"
            with (
                patch.object(compare_history, "read_days", side_effect=read_partitions),
                patch.object(compare_history, "fit_model", side_effect=capture_fitted_model),
                redirect_stdout(StringIO()),
            ):
                compare_history.run(
                    Path(directory) / "cache", output, train_cutoff="2018-05-10",
                    score_start="2018-05-22", score_end="2018-05-23",
                )

            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["train_transactions"], 29)
            self.assertEqual(summary["train_fraud_transactions"], 1)
            self.assertEqual(summary["test_days"], 1)
            self.assertEqual(summary["holdout_transactions"], 2)

            daily = pd.read_csv(output / "daily_metrics.csv")
            self.assertEqual(daily["date"].tolist(), ["2018-05-22"])
            self.assertEqual(daily["eligible_cards"].tolist(), [1])
            for name in ("baseline", "with_history"):
                with self.subTest(model=name):
                    queue = pd.read_csv(output / f"{name}_queue.csv")
                    self.assertEqual(queue["TRANSACTION_ID"].tolist(), [eligible_id])
                    self.assertEqual(summary[name]["fraud_card_days_hit"], 1)

        # The April 5 training row uses its April 4 purchase as history even
        # though April 4 is before the training window. Other ratios are 1.
        history_scaler = fitted_models[1][0]
        self.assertEqual(history_scaler.feature_names_in_[-1], "relative_amount")
        self.assertAlmostEqual(history_scaler.mean_[-1], (20. + 28.) / 29.)

    def test_manifest_gap_is_rejected_before_reading_partitions(self):
        early_day = "2018-04-01"
        late_day = "2018-04-03"
        partition = pd.DataFrame({
            "TX_DATETIME": [pd.Timestamp(early_day)], "TRANSACTION_ID": [10],
            "CUSTOMER_ID": [1], "TERMINAL_ID": [1], "TX_AMOUNT": [10.], "TX_FRAUD": [0],
        })
        buffer = BytesIO()
        partition.to_pickle(buffer)
        payload = buffer.getvalue()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_manifest = root / "first.json"
            later_manifest = root / "later.json"
            first_manifest.write_text(json.dumps({early_day: sha256(payload).hexdigest()}), encoding="utf-8")
            later_manifest.write_text(json.dumps({late_day: "0" * 64}), encoding="utf-8")
            cache = root / "raw"

            with patch.object(handbook_data, "urlopen", side_effect=AssertionError("Unexpected download")) as download:
                with self.assertRaisesRegex(ValueError, "Missing checksums.*2018-04-02"):
                    handbook_data.read_days(
                        cache, first_manifest, additional_manifests=(later_manifest,),
                        dates=pd.date_range(early_day, late_day),
                    )
                self.assertFalse(cache.exists())

                cache.mkdir()
                cached_partition = cache / f"{early_day}.pkl"
                cached_partition.write_bytes(payload)
                observed = handbook_data.read_days(
                    cache, first_manifest, additional_manifests=(later_manifest,),
                    dates=pd.date_range(early_day, periods=1),
                )
                download.assert_not_called()

            pd.testing.assert_frame_equal(observed, partition[handbook_data.COLUMNS])
            self.assertEqual(list(cache.iterdir()), [cached_partition])
