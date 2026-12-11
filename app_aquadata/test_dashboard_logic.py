import unittest
from datetime import date

import pandas as pd

from app_aquadata import app


class DashboardLogicTests(unittest.TestCase):
    def test_parse_dates_accepts_categorical_date_columns(self):
        values = pd.Series(
            pd.Categorical(["2024-01-01", "2024-02-01"])
        )
        parsed = app._parse_dates(values)

        self.assertEqual(str(parsed.dtype), "datetime64[ns]")
        self.assertEqual(parsed.iloc[0], pd.Timestamp("2024-01-01"))

    def test_series_columns_are_ordered_from_oldest_to_newest(self):
        frame = pd.DataFrame(
            columns=["0_anterior", "2_anterior", "12_anterior", "feature"]
        )

        self.assertEqual(
            app._series_columns(frame),
            ["12_anterior", "2_anterior", "0_anterior"],
        )

    def test_positive_rate_ignores_unlabeled_values(self):
        frame = pd.DataFrame({"target": [0, 1, None, 2]})

        self.assertEqual(app._positive_rate(frame, "target"), 0.5)

    def test_raw_filters_apply_dates_categories_and_numeric_ranges(self):
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    ["2024-01-01", "2024-02-01", "2025-01-01"]
                ),
                "actividad": pd.Categorical(["A", "B", "A"]),
                "consumo_medido": [15.0, 20.0, 18.0],
            }
        )
        schema = {
            "columns": [
                {"name": "date"},
                {"name": "actividad", "values": ["A", "B"]},
                {"name": "consumo_medido", "minimum": 0.0, "maximum": 20.0},
            ]
        }

        filtered = app._apply_raw_filters(
            frame,
            "date",
            (date(2024, 1, 1), date(2024, 12, 31)),
            {
                "actividad": ("values", ["A"]),
                "consumo_medido": ("range", (10.0, 16.0)),
            },
            schema,
        )

        self.assertEqual(filtered.index.tolist(), [0])


if __name__ == "__main__":
    unittest.main()
