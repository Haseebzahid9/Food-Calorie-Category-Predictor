"""
train.py - Food Calorie Category Predictor
==========================================
Trains Decision Tree, Random Forest, and KNN classifiers,
compares their performance, and saves the best model.

Run:
    python train.py
"""

import os
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for all platforms
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ─── Colour helpers (ANSI) ──────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RED    = "\033[91m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def cprint(text, colour=CYAN):
    print(f"{colour}{text}{RESET}")

# ─── Paths ───────────────────────────────────────────────────────────────────
DATA_PATH   = "data/food_dataset.csv"
IMAGES_DIR  = "images"
MODELS_DIR  = "models"

os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ─── 1. Load & inspect dataset ───────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    """
    Load the CSV and print basic diagnostics.
    Knowing the shape, dtypes, and missing-value counts up front
    prevents silent errors during modelling.
    """
    cprint("\n[1] Loading Dataset", BOLD)
    df = pd.read_csv(path)
    print(f"    Shape      : {df.shape}")
    print(f"    Columns    : {list(df.columns)}")
    print(f"\n    First 5 rows:\n{df.head()}")
    return df


def inspect_data(df: pd.DataFrame) -> None:
    """Show missing values, duplicates, and statistical summary."""
    cprint("\n[2] Data Inspection", BOLD)

    missing = df.isnull().sum()
    print(f"\n    Missing values:\n{missing[missing > 0] if missing.any() else '    None'}")

    dupes = df.duplicated().sum()
    print(f"\n    Duplicate rows: {dupes}")

    print(f"\n    Statistical summary:\n{df.describe().round(2)}")


# ─── 2. Preprocessing ────────────────────────────────────────────────────────

FEATURE_COLS = ["Protein", "Carbohydrates", "Fat", "Fiber", "Sugar", "Calories"]
TARGET_COL   = "Category"

def preprocess(df: pd.DataFrame):
    """
    Clean the data and prepare features / labels.

    Why LabelEncoder?
        Scikit-learn classifiers expect numeric targets.
        LabelEncoder maps each unique string category to an integer
        (e.g. High=0, Low=1, Medium=2) and lets us decode predictions later.

    Why train-test split?
        Models learn patterns from training data. Evaluating on the same data
        gives artificially high accuracy (overfitting). A held-out test set
        (20 %) gives an unbiased estimate of real-world performance.
    """
    cprint("\n[3] Preprocessing", BOLD)

    # Drop duplicates — identical rows add no information
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"    Rows after dedup: {len(df)}")

    X = df[FEATURE_COLS].values
    y_raw = df[TARGET_COL].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    print(f"    Classes (encoded): {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # 80 % train / 20 % test; stratify keeps class proportions equal in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"    Train samples: {len(X_train)}  |  Test samples: {len(X_test)}")

    return X_train, X_test, y_train, y_test, le


# ─── 3. EDA & visualisations ─────────────────────────────────────────────────

def save_figure(filename: str) -> None:
    path = os.path.join(IMAGES_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"    Saved: {path}")


def plot_eda(df: pd.DataFrame) -> None:
    """
    Create and save all exploratory charts.

    Each chart answers a different question about the data:
      - category_distribution : are the classes balanced?
      - calories_distribution  : how are raw calories spread?
      - protein_distribution   : protein range across foods
      - sugar_distribution     : sugar range across foods
      - correlation_heatmap    : which features are linearly related?
        (strong correlation → one feature may be redundant)
    """
    cprint("\n[4] Exploratory Data Analysis", BOLD)
    palette = {"Low Calories": "#2ecc71", "Medium Calories": "#f39c12", "High Calories": "#e74c3c"}

    # 4a. Category distribution
    plt.figure(figsize=(8, 5))
    order = ["Low Calories", "Medium Calories", "High Calories"]
    ax = sns.countplot(data=df, x=TARGET_COL, order=order,
                       palette=palette, edgecolor="black")
    for bar in ax.patches:
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 3,
                int(bar.get_height()),
                ha="center", va="bottom", fontsize=11, fontweight="bold")
    plt.title("Category Distribution", fontsize=14, fontweight="bold")
    plt.xlabel("Calorie Category")
    plt.ylabel("Count")
    save_figure("category_distribution.png")

    # 4b. Calories distribution by category
    plt.figure(figsize=(9, 5))
    for cat, colour in palette.items():
        subset = df[df[TARGET_COL] == cat]["Calories"]
        subset.plot(kind="hist", bins=25, alpha=0.6, label=cat, color=colour)
    plt.title("Calories Distribution by Category", fontsize=14, fontweight="bold")
    plt.xlabel("Calories")
    plt.ylabel("Frequency")
    plt.legend()
    save_figure("calories_distribution.png")

    # 4c. Protein distribution
    plt.figure(figsize=(9, 5))
    sns.histplot(data=df, x="Protein", hue=TARGET_COL,
                 palette=palette, bins=30, kde=True,
                 hue_order=order)
    plt.title("Protein Distribution by Category", fontsize=14, fontweight="bold")
    plt.xlabel("Protein (g)")
    save_figure("protein_distribution.png")

    # 4d. Sugar distribution
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x=TARGET_COL, y="Sugar", order=order,
                palette=palette, linewidth=1.5)
    plt.title("Sugar Distribution per Category", fontsize=14, fontweight="bold")
    plt.xlabel("Category")
    plt.ylabel("Sugar (g)")
    save_figure("sugar_distribution.png")

    # 4e. Correlation heatmap
    plt.figure(figsize=(9, 7))
    corr = df[FEATURE_COLS + ["Calories"]].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                mask=mask, linewidths=0.5, square=True, vmin=-1, vmax=1)
    plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
    save_figure("heatmap.png")


# ─── 4. Training & evaluation ────────────────────────────────────────────────

MODELS = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "KNN"          : KNeighborsClassifier(n_neighbors=5),
}


def evaluate_model(name: str, model, X_train, X_test, y_train, y_test, le):
    """
    Fit a model, predict on the test set, and return a metrics dict.

    Metrics explained:
      Accuracy  — fraction of correct predictions (misleading for imbalanced data)
      Precision — of all predicted positives, how many were truly positive?
      Recall    — of all actual positives, how many did we catch?
      F1        — harmonic mean of Precision & Recall; best single metric
    """
    t0 = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - t0

    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n  -- {name} --")
    print(f"     Accuracy : {acc:.4f}")
    print(f"     Precision: {prec:.4f}")
    print(f"     Recall   : {rec:.4f}")
    print(f"     F1 Score : {f1:.4f}")
    print(f"     Train time: {elapsed:.3f}s")
    print(f"\n     Classification Report:\n"
          f"{classification_report(y_test, y_pred, target_names=le.classes_)}")

    return {"name": name, "model": model,
            "accuracy": acc, "precision": prec,
            "recall": rec, "f1": f1, "time": elapsed,
            "y_pred": y_pred}


def train_all_models(X_train, X_test, y_train, y_test, le) -> list[dict]:
    cprint("\n[5] Model Training & Evaluation", BOLD)
    results = []
    for name, model in MODELS.items():
        result = evaluate_model(name, model, X_train, X_test, y_train, y_test, le)
        results.append(result)
    return results


# ─── 5. Comparison & best-model selection ────────────────────────────────────

def print_comparison_table(results: list[dict]) -> None:
    cprint("\n[6] Model Comparison Table", BOLD)
    header = f"{'Model':<20} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Time(s)':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        row = (f"{r['name']:<20} {r['accuracy']:>10.4f} {r['precision']:>10.4f}"
               f" {r['recall']:>10.4f} {r['f1']:>10.4f} {r['time']:>10.3f}")
        print(row)


def select_best_model(results: list[dict]) -> dict:
    """Choose the model with the highest F1 score (most balanced metric)."""
    best = max(results, key=lambda r: r["f1"])
    cprint(f"\n[7] Best Model: {best['name']}  (F1={best['f1']:.4f})", GREEN + BOLD)
    return best


# ─── 6. Post-training plots ───────────────────────────────────────────────────

def plot_confusion_matrix(best: dict, le: LabelEncoder,
                          y_test: np.ndarray) -> None:
    """
    Confusion matrix shows per-class correctness at a glance.
    Bright diagonal = model predicts correctly.
    Off-diagonal cells reveal which categories are commonly confused.
    """
    cm = confusion_matrix(y_test, best["y_pred"])
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_,
                linewidths=0.5)
    plt.title(f"Confusion Matrix — {best['name']}", fontsize=13, fontweight="bold")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    save_figure("confusion_matrix.png")


def plot_feature_importance(best: dict, le: LabelEncoder) -> None:
    """
    Feature importance (tree-based models only).
    Shows which nutritional features drive predictions most strongly.
    High 'Calories' importance is expected; surprises (e.g. Sugar) are worth noting.
    """
    model = best["model"]
    if not hasattr(model, "feature_importances_"):
        cprint("    Feature importance: not available for KNN, skipping.", YELLOW)
        return

    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    features_sorted = [FEATURE_COLS[i] for i in sorted_idx]
    values_sorted   = importances[sorted_idx]

    plt.figure(figsize=(9, 5))
    bars = plt.bar(features_sorted, values_sorted,
                   color=sns.color_palette("viridis", len(features_sorted)),
                   edgecolor="black")
    for bar, val in zip(bars, values_sorted):
        plt.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.005,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    plt.title(f"Feature Importance — {best['name']}", fontsize=13, fontweight="bold")
    plt.xlabel("Feature")
    plt.ylabel("Importance Score")
    save_figure("feature_importance.png")


def plot_model_comparison(results: list[dict]) -> None:
    """Bar chart comparing all three models across the four metrics."""
    names   = [r["name"] for r in results]
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels  = ["Accuracy", "Precision", "Recall", "F1"]

    x = np.arange(len(names))
    width = 0.18

    fig, ax = plt.subplots(figsize=(11, 6))
    colours = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6"]
    for i, (metric, label, colour) in enumerate(zip(metrics, labels, colours)):
        vals = [r[metric] for r in results]
        bars = ax.bar(x + i * width, vals, width,
                      label=label, color=colour, edgecolor="black", alpha=0.85)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison", fontsize=14, fontweight="bold")
    ax.legend()
    save_figure("model_comparison.png")


# ─── 7. Save model ───────────────────────────────────────────────────────────

def save_model(best: dict, le: LabelEncoder) -> None:
    """
    Persist the trained model and label encoder with joblib.
    Joblib is preferred over pickle for scikit-learn objects because it
    efficiently serialises large numpy arrays inside the model.
    """
    cprint("\n[8] Saving Model", BOLD)
    model_path = os.path.join(MODELS_DIR, "model.pkl")
    le_path    = os.path.join(MODELS_DIR, "label_encoder.pkl")

    joblib.dump(best["model"], model_path)
    joblib.dump(le, le_path)

    print(f"    Model saved        : {model_path}")
    print(f"    Label encoder saved: {le_path}")


# ─── 8. Random sample predictions ────────────────────────────────────────────

def random_sample_predictions(df: pd.DataFrame, best: dict,
                               le: LabelEncoder, n: int = 5) -> None:
    """Print n random predictions to give a quick sanity-check."""
    cprint(f"\n[9] Random Sample Predictions (n={n})", BOLD)
    sample = df.sample(n, random_state=7)
    X_samp = sample[FEATURE_COLS].values
    preds  = le.inverse_transform(best["model"].predict(X_samp))
    probs  = best["model"].predict_proba(X_samp) if hasattr(best["model"], "predict_proba") else None

    for i, (_, row) in enumerate(sample.iterrows()):
        correct = GREEN if preds[i] == row[TARGET_COL] else RED
        print(f"\n  {CYAN}{row['Food_Name']}{RESET}")
        print(f"    Actual   : {row[TARGET_COL]}")
        print(f"    Predicted: {correct}{preds[i]}{RESET}")
        if probs is not None:
            for cls, p in zip(le.classes_, probs[i]):
                print(f"      {cls:<20}: {p * 100:.1f}%")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    overall_start = time.time()

    cprint("=" * 60, BOLD)
    cprint("   Food Calorie Category Predictor — Training Pipeline", BOLD)
    cprint("=" * 60, BOLD)

    df = load_data(DATA_PATH)
    inspect_data(df)
    X_train, X_test, y_train, y_test, le = preprocess(df)

    plot_eda(df)

    results = train_all_models(X_train, X_test, y_train, y_test, le)
    print_comparison_table(results)

    best = select_best_model(results)
    plot_confusion_matrix(best, le, y_test)
    plot_feature_importance(best, le)
    plot_model_comparison(results)

    save_model(best, le)
    random_sample_predictions(df, best, le)

    cprint(f"\nTotal execution time: {time.time() - overall_start:.2f}s", GREEN)
    cprint("\nTraining complete. Run 'python predict.py' to make predictions.", BOLD)


if __name__ == "__main__":
    main()
