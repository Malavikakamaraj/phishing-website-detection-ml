from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "phishing_model.joblib"


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run 'python src/train_model.py' first."
        )

    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    feature_names = saved["feature_names"]

    print("Enter feature values for prediction.")
    print("Expected features:")
    print(", ".join(feature_names))

    values = {}
    for feature in feature_names:
        while True:
            raw = input(f"{feature}: ").strip()
            try:
                values[feature] = float(raw)
                break
            except ValueError:
                print("Please enter a numeric value.")

    sample = pd.DataFrame([values], columns=feature_names)
    pred = int(model.predict(sample)[0])
    prob = float(model.predict_proba(sample)[0][1])

    label = "Phishing Website" if pred == 1 else "Legitimate Website"
    print(f"\nPrediction: {label}")
    print(f"Phishing probability: {prob:.4f}")


if __name__ == "__main__":
    main()
