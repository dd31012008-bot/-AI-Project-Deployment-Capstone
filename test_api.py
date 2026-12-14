import unittest
from app import app

class PredictionAPITest(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json()["status"], "healthy")

    def test_missing_features_rejected(self):
        response = self.client.post("/predict", json={"features": {}})
        self.assertEqual(response.status_code, 400)

    def test_valid_prediction(self):
        features = {f"feature_{i}": 0.1 for i in range(1, 9)}
        response = self.client.post("/predict", json={"features": features})
        self.assertEqual(response.status_code, 200)
        self.assertIn("prediction", response.get_json())

if __name__ == "__main__":
    unittest.main()
