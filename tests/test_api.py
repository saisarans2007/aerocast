"""Unit and API smoke tests for AeroSense AI backend."""

import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend"))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import main  # noqa: E402


class TestAeroSenseBackend(unittest.TestCase):
    def test_health_check(self):
        res = main.health_check()
        self.assertEqual(res["status"], "ok")
        self.assertIn("models_loaded", res)
        self.assertIn("timestamp", res)

    def test_calculate_aqi_bounds(self):
        self.assertEqual(main.calculate_aqi(0, 0), 0)
        self.assertAlmostEqual(main.calculate_aqi(50, 40), 50.0)
        self.assertAlmostEqual(main.calculate_aqi(100, 80), 100.0)
        self.assertEqual(main.calculate_aqi(800, 500), 400)

    def test_health_category_mapping(self):
        self.assertEqual(main.health_category(30)[0], "Good")
        self.assertEqual(main.health_category(85)[0], "Satisfactory")
        self.assertEqual(main.health_category(150)[0], "Moderate")
        self.assertEqual(main.health_category(250)[0], "Poor")
        self.assertEqual(main.health_category(350)[0], "Very Poor")
        self.assertEqual(main.health_category(450)[0], "Severe")

    def test_build_feature_vector_shape_and_wind(self):
        fv = main.build_feature_vector(
            2025, 6, 15, 12,
            60.0, 45.0, 30.0, 0.012,
            3.0, 4.0, 0.3,
        )
        self.assertEqual(fv.shape, (1, len(main.FEATURE_COLS)))
        self.assertAlmostEqual(fv[0, -1], 5.0)  # sqrt(3^2 + 4^2)

    def test_load_sites_returns_coordinates(self):
        sites = main.load_sites()
        self.assertGreater(len(sites), 0)
        for site in sites:
            self.assertIn("lat", site)
            self.assertIn("lon", site)

    def test_predict_city_with_mocked_weather(self):
        main.load_models()
        if main.o3_model is None or main.no2_model is None:
            self.skipTest("Trained model .pkl files not found")

        with patch("main.fetch_openmeteo", return_value=None):
            resp = main.predict_city(city="Delhi")

        self.assertEqual(resp.city, "Delhi")
        self.assertEqual(resp.weather_source, "Simulated")
        self.assertEqual(len(resp.forecast), 2)
        self.assertGreaterEqual(resp.current.o3, 0.0)
        self.assertGreaterEqual(resp.current.no2, 0.0)
        self.assertGreaterEqual(resp.current.aqi, 0.0)


if __name__ == "__main__":
    unittest.main()
