import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from app_aquadata import data_catalog


class SchemaGenerationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.consumption_path = self.root / "consumos.parquet"
        self.inspection_path = self.root / "inspecciones.parquet"
        self.schema_path = self.root / "schema.json"
        pd.DataFrame(
            {
                "instalacion": ["A", "B"],
                "categoria": ["hogar", "hogar"],
                "consumo_medido": [10.0, 20.0],
            }
        ).to_parquet(str(self.consumption_path))
        pd.DataFrame(
            {
                "instalacion": ["A", "B"],
                "is_fraud": [0, 1],
            }
        ).to_parquet(str(self.inspection_path))
        self.dataset_patch = mock.patch.dict(
            data_catalog.DATASETS,
            {
                "consumos": {
                    "label": "Consumos",
                    "path": self.consumption_path,
                    "required_fields": ["instalacion", "consumo_medido"],
                    "date_field": "date",
                },
                "inspecciones": {
                    "label": "Inspecciones",
                    "path": self.inspection_path,
                    "required_fields": ["instalacion", "is_fraud"],
                    "date_field": "date",
                },
            },
            clear=True,
        )
        self.dataset_patch.start()

    def tearDown(self):
        self.dataset_patch.stop()
        self.temporary_directory.cleanup()

    def test_schema_includes_low_cardinality_values_and_numeric_bounds(self):
        schema = data_catalog.ensure_schema(self.schema_path)
        consumption_fields = data_catalog.field_profiles(
            schema["datasets"]["consumos"]
        )

        self.assertEqual(consumption_fields["categoria"]["values"], ["hogar"])
        self.assertTrue(consumption_fields["consumo_medido"]["filterable"])
        self.assertEqual(consumption_fields["consumo_medido"]["minimum"], 10.0)
        self.assertEqual(consumption_fields["consumo_medido"]["maximum"], 20.0)

    def test_current_schema_is_reused_and_stale_schema_is_regenerated(self):
        schema = data_catalog.ensure_schema(self.schema_path)
        with mock.patch.object(
            data_catalog, "_scan_dataset", side_effect=AssertionError("unexpected scan")
        ):
            cached_schema = data_catalog.ensure_schema(self.schema_path)
        self.assertEqual(schema, cached_schema)

        previous_mtime = self.consumption_path.stat().st_mtime
        os.utime(
            str(self.consumption_path),
            (previous_mtime + 5, previous_mtime + 5),
        )
        regenerated = data_catalog.ensure_schema(self.schema_path)
        self.assertGreater(
            regenerated["datasets"]["consumos"]["source_mtime_ns"],
            schema["datasets"]["consumos"]["source_mtime_ns"],
        )

    def test_high_cardinality_text_is_skipped_but_numeric_fields_are_filterable(self):
        text_values = pd.Series(["value-{}".format(index) for index in range(150)])
        text_profile = data_catalog._profile_column("many_values", text_values)
        numeric_profile = data_catalog._profile_column("numeric", pd.Series(range(150)))

        self.assertFalse(text_profile["filterable"])
        self.assertEqual(text_profile["values"], [])
        self.assertEqual(text_profile["cardinality"], 150)
        self.assertTrue(numeric_profile["filterable"])
        self.assertEqual(numeric_profile["minimum"], 0)
        self.assertEqual(numeric_profile["maximum"], 149)


if __name__ == "__main__":
    unittest.main()
