"""
predict.py - Food Calorie Category Predictor
=============================================
Interactive prediction script.
Loads the saved model and label encoder, prompts the user for
nutritional values, and prints the predicted calorie category
with per-class probabilities.

Run:
    python predict.py
"""

import os
import sys

import joblib
import numpy as np

# ─── ANSI colours ────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RED    = "\033[91m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

MODEL_PATH = os.path.join("models", "model.pkl")
LE_PATH    = os.path.join("models", "label_encoder.pkl")

CATEGORY_COLOURS = {
    "Low Calories"   : GREEN,
    "Medium Calories": YELLOW,
    "High Calories"  : RED,
}

FEATURES = [
    ("Protein (g)",       "Protein",       0.0, 60.0),
    ("Carbohydrates (g)", "Carbohydrates", 0.0, 150.0),
    ("Fat (g)",           "Fat",           0.0, 80.0),
    ("Fiber (g)",         "Fiber",         0.0, 30.0),
    ("Sugar (g)",         "Sugar",         0.0, 100.0),
    ("Calories",          "Calories",      0.0, 1000.0),
]


def load_artifacts():
    """Load the pre-trained model and label encoder from disk."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LE_PATH):
        print(f"{RED}Model files not found. Run 'python train.py' first.{RESET}")
        sys.exit(1)
    model = joblib.load(MODEL_PATH)
    le    = joblib.load(LE_PATH)
    return model, le


def prompt_float(label: str, lo: float, hi: float) -> float:
    """
    Prompt the user for a numeric value and validate the range.
    Input validation prevents the model receiving nonsensical inputs
    (e.g. negative grams) that would produce meaningless predictions.
    """
    while True:
        raw = input(f"  {CYAN}Enter {label}{RESET}: ").strip()
        try:
            value = float(raw)
        except ValueError:
            print(f"    {RED}Please enter a numeric value.{RESET}")
            continue
        if value < lo or value > hi:
            print(f"    {YELLOW}Expected a value between {lo} and {hi}. Try again.{RESET}")
            continue
        return value


def collect_inputs() -> np.ndarray:
    """Interactively collect nutritional features from the user."""
    print(f"\n{BOLD}Enter the nutritional information for the food item:{RESET}")
    values = []
    for label, _, lo, hi in FEATURES:
        values.append(prompt_float(label, lo, hi))
    return np.array(values).reshape(1, -1)


def print_prediction(category: str, probabilities: np.ndarray,
                     class_names: list) -> None:
    """Display the prediction result with colour-coded confidence bars."""
    colour = CATEGORY_COLOURS.get(category, CYAN)
    print(f"\n{BOLD}{'=' * 50}{RESET}")
    print(f"  Predicted Category: {colour}{BOLD}{category}{RESET}")
    print(f"{BOLD}{'=' * 50}{RESET}")

    print(f"\n  Prediction Confidence:")
    for cls, prob in zip(class_names, probabilities):
        bar_len = int(prob * 30)
        bar     = "#" * bar_len + "-" * (30 - bar_len)
        col     = CATEGORY_COLOURS.get(cls, CYAN)
        print(f"    {col}{cls:<22}{RESET} [{bar}] {prob * 100:5.1f}%")


def predict_once(model, le) -> None:
    """Run one complete prediction cycle."""
    X = collect_inputs()

    pred_idx   = model.predict(X)[0]
    category   = le.inverse_transform([pred_idx])[0]
    probs      = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None

    if probs is None:
        # KNN without probability support — show binary result
        probs      = np.zeros(len(le.classes_))
        probs[pred_idx] = 1.0

    print_prediction(category, probs, list(le.classes_))


def main():
    print(f"\n{BOLD}{CYAN}")
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║   Food Calorie Category Predictor           ║")
    print("  ╚══════════════════════════════════════════════╝")
    print(RESET)

    model, le = load_artifacts()
    print(f"  {GREEN}Model loaded successfully.{RESET}")

    while True:
        predict_once(model, le)
        again = input(f"\n{BOLD}Predict another food item? (y/n): {RESET}").strip().lower()
        if again not in ("y", "yes"):
            print(f"\n{CYAN}Goodbye!{RESET}\n")
            break


if __name__ == "__main__":
    main()
