"""Smoke-test the serving contract with a mocked model worker, not real inference."""
import base64
import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from app import app


class AppSmokeTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_index_and_static_assets(self):
        for path in ("/", "/style.css", "/app.js"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)

    def test_model_not_served(self):
        self.assertEqual(self.client.get("/model.onnx").status_code, 404)
        self.assertEqual(self.client.get("/A.onnx").status_code, 404)

    def test_readiness(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["status"], "ready")

    def test_configuration(self):
        response = self.client.get("/configuration")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["mode"], "Full ensemble")
        self.assertEqual(response.json["views"], 4)
        self.assertEqual(len(response.json["settings"]), 4)

    def test_missing_image(self):
        self.assertEqual(self.client.post("/predict").status_code, 400)

    def test_invalid_image(self):
        response = self.client.post("/predict", data={"image": (io.BytesIO(b"bad"), "bad.png")})
        self.assertEqual(response.status_code, 400)

    def test_mocked_predictions(self):
        data = io.BytesIO()
        Image.new("RGB", (800, 128), "gray").save(data, "PNG")
        data.seek(0)
        scores = np.zeros((4, 128, 800), dtype=np.float32)
        # A and D overlap in the same 20x20 region, above both area thresholds.
        scores[0, :20, :20] = 0.99
        scores[3, :20, :20] = 0.99
        with patch("app.combine", return_value=(scores, {"models": {}, "ensemble_ms": 0})):
            response = self.client.post(
                "/predict", data={"image": (data, "sample.png"), "format": "mask-bits"}
            )
        self.assertEqual(response.status_code, 200)
        result = response.json
        self.assertEqual(result["counts"], [400, 0, 0, 400])
        self.assertEqual(result["affected"], 400)
        self.assertEqual(result["views"], 4)
        decoded = Image.open(io.BytesIO(base64.b64decode(result["mask_bits"])))
        self.assertEqual(decoded.size, (800, 128))
        self.assertEqual(decoded.getpixel((0, 0)), 9)
        self.assertEqual(decoded.getpixel((799, 127)), 0)


if __name__ == "__main__":
    unittest.main()
