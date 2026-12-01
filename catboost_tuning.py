
import pandas as pd
import numpy as np
import time

from pathlib import Path
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score
)

# =========================================
# 1. LOAD DATA
# =========================================

DATA_DIR = Path(__file__).resolve().parent

data = pd.read_csv(DATA_DIR / "train.csv")

X = data.drop(columns=["fraud", "transaction_id"]).copy()
y = data["fraud"]

cat_cols = ["transaction_type", "device_type"]

for col in cat_cols:
    X[col] = X[col].fillna("Missing").astype(str)

print("Total training rows:", len(X))
print("Total fraud cases:", int(y.sum()))
print("Fraud percentage:", round(y.mean() * 100, 2))


# =========================================
# 2. CONFIGURATIONS TO TEST
# =========================================

configs = [
    {"depth": 4, "learning_rate": 0.03, "l2_leaf_reg": 5, "weight": None},
    {"depth": 5, "learning_rate": 0.04, "l2_leaf_reg": 5, "weight": None},
    {"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 5, "weight": None},
    {"depth": 7, "learning_rate": 0.03, "l2_leaf_reg": 7, "weight": None},
    {"depth": 4, "learning_rate": 0.04, "l2_leaf_reg": 5, "weight": "SqrtBalanced"},
    {"depth": 5, "learning_rate": 0.04, "l2_leaf_reg": 5, "weight": "SqrtBalanced"},
    {"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 5, "weight": "SqrtBalanced"},
    {"depth": 7, "learning_rate": 0.03, "l2_leaf_reg": 7, "weight": "SqrtBalanced"},
    {"depth": 5, "learning_rate": 0.05, "l2_leaf_reg": 3, "weight": None},
    {"depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 7, "weight": "SqrtBalanced"},
]


# =========================================
# 3. FIVE-FOLD CROSS VALIDATION
# =========================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

all_results = []
all_oof = {}

for config_no, config in enumerate(configs, start=1):

    start_time = time.time()

    print("\n" + "=" * 55)
    print(f"CONFIGURATION {config_no}/{len(configs)}")
    print(config)
    print("=" * 55)

    oof = np.zeros(len(X))

    for fold, (train_idx, valid_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        X_train = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]

        y_train = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        model_args = {
            "iterations": 1200,
            "depth": config["depth"],
            "learning_rate": config["learning_rate"],
            "l2_leaf_reg": config["l2_leaf_reg"],
            "loss_function": "Logloss",
            "eval_metric": "Logloss",
            "random_seed": 42,
            "verbose": False,
            "allow_writing_files": False,
            "early_stopping_rounds": 100
        }

        if config["weight"] is not None:
            model_args["auto_class_weights"] = config["weight"]

        model = CatBoostClassifier(**model_args)

        model.fit(
            X_train,
            y_train,
            cat_features=cat_cols,
            eval_set=(X_valid, y_valid),
            verbose=False
        )

        probabilities = model.predict_proba(X_valid)[:, 1]

        oof[valid_idx] = probabilities

        print(
            f"Fold {fold}/5 completed | "
            f"Best iterations: {model.best_iteration_}"
        )

    # =====================================
    # 4. FIND BEST F1 THRESHOLD
    # =====================================

    precision, recall, thresholds = precision_recall_curve(
        y,
        oof
    )

    f1_values = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_idx = np.argmax(f1_values)
    best_threshold = thresholds[best_idx]

    predictions = (oof >= best_threshold).astype(int)

    p = precision_score(y, predictions, zero_division=0)
    r = recall_score(y, predictions, zero_division=0)
    f1 = f1_score(y, predictions, zero_division=0)

    elapsed = time.time() - start_time

    result = {
        "Config": config_no,
        "Depth": config["depth"],
        "LearningRate": config["learning_rate"],
        "L2": config["l2_leaf_reg"],
        "ClassWeight": config["weight"] or "None",
        "Threshold": best_threshold,
        "Precision": p,
        "Recall": r,
        "F1": f1,
        "TimeSeconds": round(elapsed, 1)
    }

    all_results.append(result)
    all_oof[config_no] = oof

    print("\nRESULT")
    print(f"Threshold: {best_threshold:.4f}")
    print(f"Precision: {p:.4f}")
    print(f"Recall: {r:.4f}")
    print(f"F1: {f1:.4f}")
    print(f"Time: {elapsed:.1f} seconds")


# =========================================
# 5. FINAL COMPARISON
# =========================================

leaderboard = pd.DataFrame(all_results)

leaderboard = leaderboard.sort_values(
    by=["F1", "Recall", "Precision"],
    ascending=False
)

print("\n" + "=" * 65)
print("CATBOOST TUNING LEADERBOARD")
print("=" * 65)

print(leaderboard.to_string(index=False))

leaderboard.to_csv(
    DATA_DIR / "catboost_tuning_results.csv",
    index=False
)

# Save the OOF predictions from the best configuration
best_config_no = int(leaderboard.iloc[0]["Config"])
best_oof = all_oof[best_config_no]

best_predictions = pd.DataFrame({
    "actual_fraud": y,
    "fraud_probability": best_oof
})

best_predictions.to_csv(
    DATA_DIR / "best_catboost_oof.csv",
    index=False
)

print("\nBest configuration:", best_config_no)
print("Saved catboost_tuning_results.csv")
print("Saved best_catboost_oof.csv")
