import unittest

import pandas as pd

from fraudrisk.core import build_features, day_metrics, eligible_day, score_day, train_model


class PointInTimeTests(unittest.TestCase):
    def setUp(self):
        self.day = pd.Timestamp("2018-06-03")
        self.data = pd.DataFrame({
            "TRANSACTION_ID": range(10),
            "TX_DATETIME": pd.to_datetime([
                "2018-05-19 23:59", "2018-05-20 00:00", "2018-05-25 10:00",
                "2018-05-26 23:59", "2018-05-27 00:00", "2018-05-27 18:00",
                "2018-05-28 00:00", "2018-06-03 01:00", "2018-06-03 02:00",
                "2018-06-03 23:59",
            ]),
            "CUSTOMER_ID": [0, 1, 2, 3, 4, 3, 8, 8, 9, 8],
            "TERMINAL_ID": [1, 1, 2, 1, 1, 1, 1, 1, 999, 1],
            "TX_AMOUNT": [100, 20, 30, 40, 70, 100, 30, 60, 80, 50],
            "TX_FRAUD": [1, 1, 0, 0, 1, 1, 0, 0, 0, 1],
        })

    def test_terminal_bounds_smoothing_and_unseen_terminal(self):
        computed = build_features(self.data, [self.day])
        self.assertEqual(computed.loc[7, "terminal_volume"], 2)
        self.assertAlmostEqual(computed.loc[7, "terminal_fraud_rate"], (1 + 20 / 3) / 22)
        self.assertEqual(computed.loc[8, "terminal_volume"], 0)
        self.assertAlmostEqual(computed.loc[8, "terminal_fraud_rate"], 1 / 3)
        self.assertEqual(computed.loc[7, "relative_amount"], 2)
        self.assertEqual(computed.loc[8, "relative_amount"], 80 / 70)

    def test_label_visibility_and_same_day_amount_isolation(self):
        data = self.data
        day = self.day
        before = build_features(data, [day])
        # All labels from May 28 midnight onward arrive at or after June 4 midnight.
        changed = data.copy()
        changed.loc[6:, "TX_FRAUD"] = 1 - changed.loc[6:, "TX_FRAUD"]
        pd.testing.assert_frame_equal(before, build_features(changed, [day]))
        eligible_before = eligible_day(data, day)
        eligible_after = eligible_day(changed, day)
        self.assertListEqual(eligible_before.TRANSACTION_ID.tolist(), [7, 8, 9])
        pd.testing.assert_index_equal(eligible_before.index, eligible_after.index)
        model, rows, frauds = train_model(data, day, "R1")
        self.assertEqual((rows, frauds), (4, 2))
        queue_before, _ = score_day(data, day, "R1", model)
        queue_after, _ = score_day(changed, day, "R1", model)
        pd.testing.assert_frame_equal(queue_before, queue_after)

        changed.loc[7, "TX_AMOUNT"] *= 100
        pd.testing.assert_series_equal(before.loc[9], build_features(changed, [day]).loc[9])

    def test_eligible_fraud_counts_use_all_transactions_on_the_card(self):
        queue, count = score_day(self.data, self.day, "R0", None)
        self.assertEqual(count, 2)
        self.assertListEqual(queue.TRANSACTION_ID.tolist(), [8, 7])
        self.assertEqual(day_metrics(queue, eligible_day(self.data, self.day)), {
            "eligible_cards": 2,
            "reviewed_cards": 2,
            "fraud_cards_hit": 1,
            "eligible_fraud_cards": 1,
            "card_precision_at_100": 0.5,
            "fraud_card_coverage": 1.0,
        })

    def test_empty_history_and_no_candidates(self):
        data = self.data.loc[[8]]
        computed = build_features(data, [self.day])
        self.assertEqual(computed.loc[8, "terminal_fraud_rate"], 0)
        self.assertEqual(computed.loc[8, "relative_amount"], 1)
        empty = eligible_day(data, self.day + pd.Timedelta(days=1))
        queue, count = score_day(data, self.day + pd.Timedelta(days=1), "R3", None, candidates=empty)
        self.assertEqual(count, 0)
        self.assertTrue(queue.empty)
        self.assertIsNone(day_metrics(queue, empty)["card_precision_at_100"])
        self.assertIsNone(day_metrics(queue, empty)["fraud_card_coverage"])


if __name__ == "__main__":
    unittest.main()
