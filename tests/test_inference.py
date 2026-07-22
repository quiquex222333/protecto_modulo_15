import json
import sys
import unittest
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR / "src"))

from inference import input_fn, model_fn, output_fn, predict_fn  # noqa: E402


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = model_fn(str(PROJECT_DIR / "models"))
        cls.record = {
            "price": 120,
            "reviews_per_month": 2.3,
            "calculated_host_listings_count": 5,
            "availability_365": 200,
        }

    def test_prediction_preserves_api_contract(self):
        result = predict_fn([self.record], self.model)[0]["prediction"]
        self.assertEqual(result["cluster"], 4)
        self.assertEqual(result["profile"]["name"], "Alta rotación")
        self.assertEqual(result["modelVersion"], "1.0.0")
        self.assertIn("distance", result)
        self.assertIn("trainedAt", result)

    def test_content_type_with_charset(self):
        parsed = input_fn(json.dumps(self.record), "application/json; charset=utf-8")
        self.assertEqual(parsed, [self.record])

    def test_invalid_record_is_rejected(self):
        invalid = {**self.record}
        del invalid["price"]
        with self.assertRaisesRegex(ValueError, "price"):
            predict_fn([invalid], self.model)

    def test_output_is_json(self):
        prediction = predict_fn([self.record], self.model)
        self.assertEqual(json.loads(output_fn(prediction)), prediction)


if __name__ == "__main__":
    unittest.main()
