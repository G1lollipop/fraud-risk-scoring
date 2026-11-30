import unittest

import pandas as pd

from compare_history import relative_amount


class HistoryTests(unittest.TestCase):
    def test_prior_seven_calendar_days_and_cold_start(self):
        events = pd.DataFrame({
            "TX_DATETIME": pd.to_datetime([
                "2018-04-01 23:59", "2018-04-02 00:00", "2018-04-08 23:59",
                "2018-04-09 00:00", "2018-04-09 22:00", "2018-04-09 23:00",
                "2018-04-10 01:00",
            ]),
            "CUSTOMER_ID": [1, 1, 2, 1, 1, 3, 2],
            "TX_AMOUNT": [1000., 10., 30., 100., 200., 60., 999.],
        }).sample(frac=1, random_state=5)
        ratios = relative_amount(events)
        self.assertEqual(ratios.loc[0], 1.)  # Empty history at dataset start
        self.assertEqual(ratios.loc[3], 10.)
        self.assertEqual(ratios.loc[4], 20.)  # Earlier same-day purchase is excluded
        self.assertEqual(ratios.loc[5], 3.)   # Unseen card uses pooled median of 20
