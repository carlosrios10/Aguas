import unittest
from unittest import mock

from app_aquadata import workflows


class WorkflowAdapterTests(unittest.TestCase):
    def test_training_series_runs_etl_steps_in_order(self):
        etl = mock.Mock()
        with mock.patch.object(
            workflows, "_load_legacy_module", return_value=etl
        ):
            workflows.run_workflow("training_series")

        self.assertEqual(
            etl.method_calls,
            [
                mock.call.etiquetar_consumos_inspecciones_train(),
                mock.call.series_de_consumo_etiquetadas(),
                mock.call.cleaning_feature_engineering(),
            ],
        )

    def test_inspection_refresh_only_ingests_raw_inspection_files(self):
        etl = mock.Mock()
        with mock.patch.object(
            workflows, "_load_legacy_module", return_value=etl
        ):
            workflows.run_workflow("refresh_inspections")

        etl.concatenar_nuevos_datos_inspecciones.assert_called_once_with()
        etl.etiquetar_consumos_inspecciones_train.assert_not_called()

    def test_inference_series_runs_both_steps_in_order(self):
        etl = mock.Mock()
        with mock.patch.object(
            workflows, "_load_legacy_module", return_value=etl
        ):
            workflows.run_workflow("inference_series")

        self.assertEqual(
            etl.method_calls,
            [
                mock.call.series_de_consumo_mes_especifico(),
                mock.call.cleaning_feature_engineering_mes_especifico(),
            ],
        )


if __name__ == "__main__":
    unittest.main()
