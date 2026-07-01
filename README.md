# 🥗 Food Calorie Category Predictor

> A complete, end-to-end Machine Learning project that predicts whether a food item falls into **Low**, **Medium**, or **High** calorie categories based on its nutritional composition.

<br>

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?style=flat-square&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-Data-green?style=flat-square&logo=pandas)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

---

## 📌 Table of Contents

- [About the Project](#-about-the-project)
- [Demo](#-demo)
- [Technologies Used](#-technologies-used)
- [Dataset](#-dataset)
- [ML Workflow](#-ml-workflow)
- [Algorithms Used](#-algorithms-used)
- [Model Results](#-model-results)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [How to Run](#-how-to-run)
- [Screenshots](#-screenshots)
- [Future Improvements](#-future-improvements)
- [License](#-license)
- [Author](#-author)

---

## 📖 About the Project

Eating well starts with understanding nutrition. This project demonstrates a **complete supervised Machine Learning pipeline** — from synthetic data generation through exploratory analysis, model training, evaluation, and interactive prediction — using only classical ML algorithms and Python's standard data-science stack.

**What it does:**
- Takes 6 nutritional values as input (Protein, Carbs, Fat, Fiber, Sugar, Calories)
- Predicts one of three calorie categories: `Low Calories`, `Medium Calories`, `High Calories`
- Shows prediction confidence as a percentage for each class
- Automatically selects the best-performing model from three candidates

---

## 🎬 Demo

```
  ╔══════════════════════════════════════════════╗
  ║   Food Calorie Category Predictor           ║
  ╚══════════════════════════════════════════════╝

Enter the nutritional information for the food item:
  Enter Protein (g)      : 12
  Enter Carbohydrates (g): 20
  Enter Fat (g)          : 8
  Enter Fiber (g)        : 5
  Enter Sugar (g)        : 6
  Enter Calories         : 180

==================================================
  Predicted Category:  Medium Calories
==================================================

  Prediction Confidence:
    High Calories          [------------------------------]  10.0%
    Low Calories           [------                        ]   8.0%
    Medium Calories        [######################--------]  82.0%
```

---

## 🛠 Technologies Used

| Library | Version | Purpose |
|---|---|---|
| **Python** | 3.9+ | Core programming language |
| **Pandas** | Latest | Data loading, cleaning, manipulation |
| **NumPy** | Latest | Numerical operations and array handling |
| **Scikit-learn** | Latest | ML algorithms, preprocessing, evaluation |
| **Matplotlib** | Latest | Base plotting library |
| **Seaborn** | Latest | Statistical data visualisation |
| **Joblib** | Latest | Model serialisation (save/load) |

> No deep learning. No TensorFlow. No PyTorch. Pure classical ML.

---

## 📊 Dataset

A custom dataset of **500 realistic food records** was generated from real nutritional reference values (USDA / nutritionvalue.org), then augmented with small Gaussian noise (2–8%) to add natural variation.

### Columns

| Column | Description | Unit |
|---|---|---|
| `Food_Name` | Name of the food item | — |
| `Protein` | Protein content | g |
| `Carbohydrates` | Total carbohydrate content | g |
| `Fat` | Total fat content | g |
| `Fiber` | Dietary fiber content | g |
| `Sugar` | Total sugar content | g |
| `Calories` | Total energy value | kcal |
| `Category` | Target label | Low / Medium / High |

### Food Categories Covered

`Fruits` · `Vegetables` · `Fast Food` · `Desserts` · `Breakfast` · `Drinks` · `Seafood` · `Chicken` · `Beef` · `Rice` · `Pasta` · `Snacks` · `Bakery` · `Traditional Foods` · `Salads` · `Healthy Foods`

### Calorie Boundaries

| Category | Approx. Range |
|---|---|
| Low Calories | < 100 kcal |
| Medium Calories | 100 – 300 kcal |
| High Calories | > 300 kcal |

---

## 🔄 ML Workflow

```
┌─────────────┐    ┌─────────────┐    ┌──────────────────┐    ┌──────────────┐
│  Load Data  │ -> │     EDA     │ -> │  Preprocessing   │ -> │    Train     │
└─────────────┘    └─────────────┘    └──────────────────┘    └──────────────┘
                                                                      │
┌─────────────┐    ┌─────────────┐    ┌──────────────────┐           │
│   Predict   │ <- │ Save Model  │ <- │  Select Best     │ <---------┘
└─────────────┘    └─────────────┘    └──────────────────┘
```

1. **Load** — Read CSV, display shape, dtypes, first rows
2. **Inspect** — Check missing values, duplicates, statistical summary
3. **EDA** — Generate 5 charts (distribution, heatmap, etc.)
4. **Preprocess** — Drop duplicates, encode labels, 80/20 stratified split
5. **Train** — Fit Decision Tree, Random Forest, and KNN
6. **Evaluate** — Accuracy, Precision, Recall, F1, Confusion Matrix
7. **Select** — Auto-pick the model with highest weighted F1
8. **Save** — Persist model and encoder with Joblib
9. **Predict** — Interactive CLI with colour-coded confidence output

---

## 🤖 Algorithms Used

| Algorithm | Description |
|---|---|
| **Decision Tree** | Simple, interpretable baseline. Learns explicit if/else rules from feature splits. Fast to train but prone to overfitting on deep trees. |
| **Random Forest** | Ensemble of 200 decision trees (bagging). Reduces overfitting by averaging predictions. Usually the top performer on structured/tabular data. |
| **KNN (K=5)** | Non-parametric. Predicts based on the 5 nearest training samples. No training phase — all computation happens at prediction time. |

---

## 📈 Model Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Decision Tree | 95.00% | 0.9505 | 0.9500 | 0.9501 |
| **Random Forest** | **99.00%** | **0.9903** | **0.9900** | **0.9900** |
| KNN | 98.00% | 0.9800 | 0.9800 | 0.9800 |

✅ **Random Forest** was automatically selected as the best model.

> **Why Random Forest wins:** Averaging 200 diverse trees cancels out individual errors and variance, making it robust against both overfitting (unlike single Decision Tree) and scale sensitivity (unlike KNN).

---

## 📁 Project Structure

```
Food-Calorie-Category-Predictor/
│
├── data/
│   ├── food_dataset.csv          # 500-record nutritional dataset
│   └── generate_dataset.py       # Script to regenerate the dataset
│
├── images/
│   ├── category_distribution.png
│   ├── calories_distribution.png
│   ├── protein_distribution.png
│   ├── sugar_distribution.png
│   ├── heatmap.png
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   └── model_comparison.png
│
├── models/
│   ├── model.pkl                 # Saved best model (Random Forest)
│   └── label_encoder.pkl         # Saved LabelEncoder
│
├── train.py                      # Full training pipeline
├── predict.py                    # Interactive prediction CLI
├── requirements.txt              # Python dependencies
├── README.md
├── LICENSE
└── .gitignore
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9 or later — [Download](https://www.python.org/downloads/)
- Git — [Download](https://git-scm.com/)

### Installation

**1. Clone the repository**

```bash
git clone https://github.com/Haseebzahid9/Food-Calorie-Category-Predictor.git
```

**2. Navigate into the project folder**

```bash
cd Food-Calorie-Category-Predictor
```

**3. Create a virtual environment (recommended)**

```bash
python -m venv venv
```

**4. Activate the virtual environment**

On Windows:
```bash
venv\Scripts\activate
```

On macOS / Linux:
```bash
source venv/bin/activate
```

**5. Install dependencies**

```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run

### Train the model

```bash
python train.py
```

This will:
- Print dataset statistics and data inspection results
- Generate and save 8 EDA charts inside `images/`
- Train and compare Decision Tree, Random Forest, and KNN
- Print a model comparison table
- Save `models/model.pkl` and `models/label_encoder.pkl`
- Run 5 random sample predictions as a sanity check

### Make predictions interactively

```bash
python predict.py
```

Enter the nutritional values when prompted. Type `n` to exit after each prediction.

### Regenerate the dataset (optional)

```bash
python data/generate_dataset.py
```

---

## 🖼 Screenshots

### Category Distribution
![Category Distribution](images/category_distribution.png)

### Correlation Heatmap
![Heatmap](images/heatmap.png)

### Feature Importance
![Feature Importance](images/feature_importance.png)

### Model Comparison
![Model Comparison](images/model_comparison.png)

### Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

---

## 🔮 Future Improvements

- [ ] Add a web interface with **Streamlit** for browser-based predictions
- [ ] Expand dataset using the real **USDA FoodData Central API**
- [ ] Add **k-fold cross-validation** for more robust performance estimates
- [ ] Hyperparameter tuning with **GridSearchCV** / **RandomizedSearchCV**
- [ ] Deploy as a **REST API** with FastAPI + Docker
- [ ] Add nutritional advice and meal recommendations alongside predictions
- [ ] Support food image recognition using a CNN

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

## 👤 Author

**Haseeb Zahid**

- GitHub: [@Haseebzahid9](https://github.com/Haseebzahid9)

---

<p align="center">
  Made with Python and Scikit-learn
</p>
