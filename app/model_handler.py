import os
import joblib
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
MODEL_PATH = os.path.join(PROJECT_DIR, "models", "model_v1.pkl")


_artifact = None


def load_model():
    global _artifact

    if _artifact is None:
        _artifact = joblib.load(MODEL_PATH)

    return _artifact


def predict_default(input_data: dict) -> dict:
    artifact = load_model()

    model = artifact["model"]
    feature_names = artifact["feature_names"]
    model_version = artifact["model_version"]

    missing_features = [feature for feature in feature_names if feature not in input_data]

    if missing_features:
        raise ValueError(f"Missing required features: {missing_features}")

    features = pd.DataFrame(
        [[input_data[feature] for feature in feature_names]],
        columns=feature_names
    )

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    return {
        "prediction": int(prediction),
        "probability": float(probability),
        "model_version": model_version
    }
