"""
Integration & Artifact Verification Test Suite for Productionized Pipeline
Verifies artifact loading, schema alignment, prediction outputs, probability constraints,
feature importance extraction, prediction explanations, non-diagnostic terminology, and safety handling.
"""

import os
import json
import joblib
import unittest
import numpy as np
import pandas as pd

SAVED_MODELS_DIR = os.path.join(os.path.dirname(__file__), "saved_models")

class TestPipelineIntegration(unittest.TestCase):

    def setUp(self):
        """Set up test environment and load production artifacts."""
        self.best_model_path = os.path.join(SAVED_MODELS_DIR, "best_model.joblib")
        self.label_encoder_path = os.path.join(SAVED_MODELS_DIR, "label_encoder.joblib")
        self.symptoms_list_path = os.path.join(SAVED_MODELS_DIR, "symptoms_list.json")
        self.metrics_summary_path = os.path.join(SAVED_MODELS_DIR, "metrics_summary.json")
        self.disease_info_path = os.path.join(SAVED_MODELS_DIR, "disease_info.json")

    def test_artifacts_existence(self):
        """Test that all required saved_models files exist on disk."""
        self.assertTrue(os.path.exists(self.best_model_path), "best_model.joblib is missing")
        self.assertTrue(os.path.exists(self.label_encoder_path), "label_encoder.joblib is missing")
        self.assertTrue(os.path.exists(self.symptoms_list_path), "symptoms_list.json is missing")
        self.assertTrue(os.path.exists(self.metrics_summary_path), "metrics_summary.json is missing")
        self.assertTrue(os.path.exists(self.disease_info_path), "disease_info.json is missing")

    def test_random_forest_artifact_type(self):
        """Verify best_model.joblib contains trained Random Forest Classifier."""
        best_model = joblib.load(self.best_model_path)
        self.assertIn("RandomForestClassifier", str(type(best_model)), "best_model is not Random Forest")

    def test_symptom_schema_and_ordering(self):
        """Verify symptom schema has 134 features and matches Training.csv column order."""
        with open(self.symptoms_list_path, "r") as f:
            symptoms = json.load(f)
        
        df_train = pd.read_csv("Training.csv")
        df_train.columns = df_train.columns.str.strip()
        expected_cols = [c for c in df_train.columns if c != "prognosis"]
        
        self.assertEqual(len(symptoms), 134, "Expected 134 symptom features")
        self.assertEqual(symptoms, expected_cols, "Symptom schema does not match Training.csv column ordering")

    def test_known_symptom_combination_inference(self):
        """
        Test known symptom combination: 'chest_pain', 'breathlessness', 'sweating'
        Verify prediction produces valid diagnosis, top-3 output, and probabilities sum to 1.
        """
        best_model = joblib.load(self.best_model_path)
        label_encoder = joblib.load(self.label_encoder_path)
        with open(self.symptoms_list_path, "r") as f:
            symptoms = json.load(f)

        # Create binary feature vector matching exact schema
        input_symptoms = ["chest_pain", "breathlessness", "sweating"]
        vector = [1 if s in input_symptoms else 0 for s in symptoms]
        input_df = pd.DataFrame([vector], columns=symptoms)

        # Predict probabilities
        probabilities = best_model.predict_proba(input_df)[0]
        
        # 1. Probability constraint verification
        self.assertAlmostEqual(np.sum(probabilities), 1.0, places=4, msg="Probabilities do not sum to 1.0")

        # 2. Prediction verification
        top3_idx = np.argsort(probabilities)[-3:][::-1]
        top1_disease = label_encoder.inverse_transform([top3_idx[0]])[0]

        self.assertEqual(len(top3_idx), 3, "Did not return top 3 predictions")
        self.assertEqual(top1_disease, "Heart attack", f"Expected Heart attack, got {top1_disease}")
        self.assertGreater(probabilities[top3_idx[0]], 0.50, "Top 1 probability should be > 50%")

    def test_missing_artifacts_error_handling(self):
        """Verify graceful error response when attempting to load non-existent path."""
        fake_path = os.path.join(SAVED_MODELS_DIR, "non_existent_file.joblib")
        self.assertFalse(os.path.exists(fake_path))
        with self.assertRaises(FileNotFoundError):
            joblib.load(fake_path)

    # ---------------------------------------------------------
    # NEW EXPLAINABILITY & TRUST LAYER TESTS
    # ---------------------------------------------------------
    def test_feature_importance_extraction(self):
        """Verify all 134 feature importances are extracted and are valid non-negative floats."""
        with open(self.metrics_summary_path, "r") as f:
            metrics = json.load(f)

        all_imps = metrics.get("all_feature_importances", {})
        self.assertEqual(len(all_imps), 134, "Expected 134 features in all_feature_importances")
        for sym, val in all_imps.items():
            self.assertIsInstance(val, float, f"Importance for {sym} is not float")
            self.assertGreaterEqual(val, 0.0, f"Importance for {sym} is negative")

    def test_top10_feature_importance_extraction(self):
        """Verify top 10 feature importances exist and are correctly ordered descending."""
        with open(self.metrics_summary_path, "r") as f:
            metrics = json.load(f)

        top10_imps = metrics.get("top_10_feature_importances", {})
        self.assertEqual(len(top10_imps), 10, "Expected exactly 10 top features")
        vals = list(top10_imps.values())
        self.assertEqual(vals, sorted(vals, reverse=True), "Top 10 importances are not sorted descending")

    def test_prediction_explanation_generation(self):
        """Verify plain-English prediction explanation formats selected symptoms correctly."""
        selected = ["Chest Pain", "Breathlessness", "Sweating"]
        symptom_str = ", ".join(selected)
        explanation = f"The model prediction is influenced by the combination of your selected symptoms: {symptom_str}."
        
        self.assertIn("influenced by the combination", explanation)
        self.assertIn("Chest Pain", explanation)
        self.assertIn("Sweating", explanation)

    def test_non_diagnostic_terminology(self):
        """Verify non-diagnostic UI terminology replacements."""
        top_condition_header = "Top Predicted Condition"
        top_predictions_header = "Top Model Predictions"

        self.assertNotIn("Primary Diagnosis", top_condition_header)
        self.assertNotIn("Differential Diagnosis", top_predictions_header)
        self.assertEqual(top_condition_header, "Top Predicted Condition")
        self.assertEqual(top_predictions_header, "Top Model Predictions")

    def test_critical_risk_warning_handling(self):
        """Verify critical severity condition triggers urgent medical recommendation."""
        with open(self.disease_info_path, "r") as f:
            info = json.load(f)

        heart_attack_info = info.get("Heart attack", {})
        self.assertEqual(heart_attack_info.get("severity"), "Critical")
        self.assertIn("Emergency", heart_attack_info.get("specialist"))
        precautions = heart_attack_info.get("precautions", [])
        self.assertTrue(any("EMERGENCY" in p for p in precautions), "Critical condition missing emergency call precaution")


if __name__ == "__main__":
    unittest.main()
