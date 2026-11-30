import unittest

import pandas as pd

from baseline import DAY, DELAY, TEST_START, evaluate, features, fit_model, rank_cards, released_labels


class AmountScore:
    def predict_proba(self, x):
        p = x.amount / 100
        return pd.concat([1 - p, p], axis=1).to_numpy()


class ReplayTests(unittest.TestCase):
    def test_training_boundary_applies_to_scaler_and_model(self):
        times = [TEST_START - DELAY - DAY, TEST_START - DELAY - pd.Timedelta(seconds=1),
                 TEST_START - DELAY, TEST_START]
        events = pd.DataFrame({"TRANSACTION_ID": range(4), "TX_DATETIME": times,
                               "TX_AMOUNT": [1., 3., 1000., 2000.]})
        labels = events[["TRANSACTION_ID"]].assign(available_at=events.TX_DATETIME + DELAY,
                                                   TX_FRAUD=[0, 1, 1, 1])
        model, n, positives = fit_model(events, labels, TEST_START)
        self.assertEqual((n, positives), (2, 1))
        self.assertEqual(model[0].mean_[0], 2.)
        self.assertEqual(released_labels(labels, TEST_START + DAY).TRANSACTION_ID.tolist(), [0, 1, 2])
        self.assertEqual(list(features(events)), ["amount", "night", "weekend"])

    def test_card_budget_ties_and_delayed_outcome(self):
        events = pd.DataFrame({"TRANSACTION_ID": [12, 11, 10, 13, 14], "TX_DATETIME": TEST_START,
                               "CUSTOMER_ID": [2, 2, 3, 4, 5], "TX_AMOUNT": [90, 10, 90, 50, 99]})
        queue, count = rank_cards(events, AmountScore(), known_cards={5}, budget=2)
        self.assertEqual(count, 3)
        self.assertEqual(queue.TRANSACTION_ID.tolist(), [12, 10])
        queue.insert(0, "date", TEST_START)
        # The lower-scored transaction on card 2 was fraudulent.
        outcomes = events.assign(TX_FRAUD=[0, 1, 0, 1, 1])
        days = [TEST_START, TEST_START + DAY]
        result = evaluate(queue, outcomes, days)
        self.assertEqual(result.fraud_cards_hit.tolist(), [1, 0])
        self.assertEqual(result.reviewed_cards.tolist(), [2, 0])
        empty, count = rank_cards(events, AmountScore(), known_cards={2, 3, 4, 5})
        self.assertTrue(empty.empty)
        self.assertEqual(count, 0)


if __name__ == "__main__":
    unittest.main()
