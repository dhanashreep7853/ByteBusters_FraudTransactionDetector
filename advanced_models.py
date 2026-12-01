
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score
)

from imblearn.ensemble import (
    BalancedRandomForestClassifier,
    EasyEnsembleClassifier
)

from catboost import CatBoostClassifier


# =====================================
# 1. LOAD DATA
# =====================================

DATA_DIR = Path(__file__).resolve().parent

train = pd.read_csv(DATA_DIR / "train.csv")

X = train.drop(columns=["fraud", "transaction_id"])
y = train["fraud"]

cat_cols = ["transaction_type", "device_type"]
num_cols = [c for c in X.columns if c not in cat_cols]

print("Dataset:", X.shape)
print("Fraud cases:", int(y.sum()))


# =====================================
# 2. PREPROCESSING
# =====================================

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


# =====================================
# 3. DEFINE MODELS
# =====================================

models = {

    "ExtraTrees": Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", ExtraTreesClassifier(
            n_estimators=500,
            max_features=0.8,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "BalancedRandomForest": Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", BalancedRandomForestClassifier(
            n_estimators=300,
            sampling_strategy="all",
            replacement=True,
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "EasyEnsemble": Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", EasyEnsembleClassifier(
            n_estimators=10,
            random_state=42,
            n_jobs=-1
        ))
    ])
}


# =====================================
# 4. CATBOOST PREPARATION
# =====================================

def prepare_catboost(data):

    result = data.copy()

    for col in cat_cols:
        result[col] = (
            result[col]
            .fillna("Missing")
            .astype(str)
        )

    return result


# =====================================
# 5. FIVE-FOLD CROSS VALIDATION
# =====================================

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_predictions = {
    name: np.zeros(len(X))
    for name in models
}

oof_predictions["CatBoost"] = np.zeros(len(X))


for fold, (train_idx, valid_idx) in enumerate(
    skf.split(X, y), start=1
):

    print(f"\n========== FOLD {fold} ==========")

    X_train = X.iloc[train_idx]
    X_valid = X.iloc[valid_idx]

    y_train = y.iloc[train_idx]
    y_valid = y.iloc[valid_idx]

    # Train the three ensemble models
    for name, model in models.items():

        print("Training:", name)

        fold_model = clone(model)

        fold_model.fit(X_train, y_train)

        probabilities = fold_model.predict_proba(
            X_valid
        )[:, 1]

        oof_predictions[name][valid_idx] = probabilities

    # Train CatBoost
    print("Training: CatBoost")

    X_train_cat = prepare_catboost(X_train)
    X_valid_cat = prepare_catboost(X_valid)

    cat_model = CatBoostClassifier(
        iterations=700,
        depth=5,
        learning_rate=0.04,
        loss_function="Logloss",
        auto_class_weights="SqrtBalanced",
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

    oof_predictions["CatBoost"][valid_idx] = (
        cat_probabilities
    )

    print("Fold completed.")


# =====================================
# 6. EVALUATE OOF PREDICTIONS
# =====================================

results = []

for name, probabilities in oof_predictions.items():

    precision, recall, thresholds = precision_recall_curve(
        y,
        probabilities
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (
            precision[:-1] + recall[:-1] + 1e-10
        )
    )

    best_index = np.argmax(f1_values)
    best_threshold = thresholds[best_index]

    predictions = (
        probabilities >= best_threshold
    ).astype(int)

    p = precision_score(
        y, predictions, zero_division=0
    )

    r = recall_score(
        y, predictions, zero_division=0
    )

    f1 = f1_score(
        y, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Threshold": best_threshold,
        "Precision": p,
        "Recall": r,
        "F1 Score": f1
    })

    print(f"\n========== {name} ==========")
    print(f"Threshold: {best_threshold:.4f}")
    print(f"Precision: {p:.4f}")
    print(f"Recall: {r:.4f}")
    print(f"F1 Score: {f1:.4f}")


# =====================================
# 7. FINAL LEADERBOARD
# =====================================

leaderboard = pd.DataFrame(results)

leaderboard = leaderboard.sort_values(
    by=["F1 Score", "Recall", "Precision"],
    ascending=False
)

print("\n========== ADVANCED MODEL LEADERBOARD ==========")
print(leaderboard.to_string(index=False))

leaderboard.to_csv(
    DATA_DIR / "advanced_model_comparison.csv",
    index=False
)

print("\nSaved advanced_model_comparison.csv")
print("Best model:", leaderboard.iloc[0]["Model"])
