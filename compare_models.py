
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix
)

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier


# -----------------------------------
# 1. LOAD DATA
# -----------------------------------

DATA_DIR = Path(__file__).resolve().parent

train = pd.read_csv(DATA_DIR / "train.csv")

print("Dataset loaded successfully!")
print("Training shape:", train.shape)


# -----------------------------------
# 2. SEPARATE FEATURES AND TARGET
# -----------------------------------

X = train.drop(columns=["fraud", "transaction_id"])
y = train["fraud"]

cat_cols = ["transaction_type", "device_type"]
num_cols = [col for col in X.columns if col not in cat_cols]

# Same validation split for every model
X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_valid))
print("Fraud percentage:", round(y.mean() * 100, 2), "%")


# -----------------------------------
# 3. PREPROCESSING FOR LIGHTGBM/XGBOOST
# -----------------------------------

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, num_cols),
    ("categorical", categorical_pipeline, cat_cols)
])

X_train_encoded = preprocessor.fit_transform(X_train)
X_valid_encoded = preprocessor.transform(X_valid)


# -----------------------------------
# 4. PREPARE CATBOOST DATA
# -----------------------------------

X_train_cat = X_train.copy()
X_valid_cat = X_valid.copy()

for col in cat_cols:
    X_train_cat[col] = X_train_cat[col].fillna("Missing").astype(str)
    X_valid_cat[col] = X_valid_cat[col].fillna("Missing").astype(str)


# -----------------------------------
# 5. THRESHOLD TUNING
# -----------------------------------

def evaluate_model(name, y_true, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = np.argmax(f1_values)
    best_threshold = thresholds[best_index]

    predictions = (
        probabilities >= best_threshold
    ).astype(int)

    result = {
        "Model": name,
        "Threshold": best_threshold,
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1 Score": f1_score(y_true, predictions, zero_division=0)
    }

    print(f"\n{'=' * 45}")
    print(name)
    print("=" * 45)

    for metric, value in result.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, predictions))

    return result


# -----------------------------------
# 6. CATBOOST
# -----------------------------------

print("\nTraining CatBoost...")

cat_model = CatBoostClassifier(
    iterations=500,
    depth=5,
    learning_rate=0.04,
    loss_function="Logloss",
    random_seed=42,
    verbose=False,
    allow_writing_files=False
)

cat_model.fit(
    X_train_cat,
    y_train,
    cat_features=cat_cols
)

cat_probabilities = cat_model.predict_proba(
    X_valid_cat
)[:, 1]


# -----------------------------------
# 7. LIGHTGBM
# -----------------------------------

print("\nTraining LightGBM...")

lgb_model = LGBMClassifier(
    n_estimators=500,
    learning_rate=0.04,
    num_leaves=15,
    max_depth=-1,
    random_state=42,
    verbosity=-1,
    n_jobs=-1
)

lgb_model.fit(
    X_train_encoded,
    y_train
)

lgb_probabilities = lgb_model.predict_proba(
    X_valid_encoded
)[:, 1]


# -----------------------------------
# 8. XGBOOST
# -----------------------------------

print("\nTraining XGBoost...")

xgb_model = XGBClassifier(
    n_estimators=500,
    max_depth=4,
    learning_rate=0.04,
    subsample=0.9,
    colsample_bytree=0.9,
    objective="binary:logistic",
    eval_metric="logloss",
    reg_lambda=3,
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

xgb_model.fit(
    X_train_encoded,
    y_train
)

xgb_probabilities = xgb_model.predict_proba(
    X_valid_encoded
)[:, 1]


# -----------------------------------
# 9. COMPARE ALL MODELS
# -----------------------------------

results = []

results.append(
    evaluate_model("CatBoost", y_valid, cat_probabilities)
)

results.append(
    evaluate_model("LightGBM", y_valid, lgb_probabilities)
)

results.append(
    evaluate_model("XGBoost", y_valid, xgb_probabilities)
)


# -----------------------------------
# 10. FINAL LEADERBOARD
# -----------------------------------

leaderboard = pd.DataFrame(results)

leaderboard = leaderboard.sort_values(
    by=["F1 Score", "Recall", "Precision"],
    ascending=False
)

print("\n\n========== FINAL LEADERBOARD ==========")
print(leaderboard.to_string(index=False))

leaderboard.to_csv(
    DATA_DIR / "model_comparison.csv",
    index=False
)

print("\nSaved: model_comparison.csv")

print("\nBest model:", leaderboard.iloc[0]["Model"])
print("Best validation F1:", round(leaderboard.iloc[0]["F1 Score"], 4))
