
import pandas as pd
import numpy as np

from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    precision_recall_curve
)

# 1. Load data
train = pd.read_csv("train.csv")

X = train.drop(columns=["fraud", "transaction_id"])
y = train["fraud"]

cat_cols = ["transaction_type", "device_type"]

for col in cat_cols:
    X[col] = X[col].fillna("Missing").astype(str)

# 2. Five-fold stratified cross-validation
skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_probabilities = np.zeros(len(X))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):

    print(f"\n========== FOLD {fold} ==========")

    X_train = X.iloc[train_idx]
    X_val = X.iloc[val_idx]

    y_train = y.iloc[train_idx]
    y_val = y.iloc[val_idx]

    model = CatBoostClassifier(
        iterations=700,
        depth=5,
        learning_rate=0.04,
        loss_function="Logloss",
        auto_class_weights="SqrtBalanced",
        random_seed=42,
        verbose=False,
        allow_writing_files=False
    )

    model.fit(
        X_train,
        y_train,
        cat_features=cat_cols,
        eval_set=(X_val, y_val),
        early_stopping_rounds=80
    )

    oof_probabilities[val_idx] = (
        model.predict_proba(X_val)[:, 1]
    )

    print("Fold completed.")

# 3. Find threshold using out-of-fold predictions
precision, recall, thresholds = precision_recall_curve(
    y,
    oof_probabilities
)

f1_values = (
    2 * precision[:-1] * recall[:-1] /
    (precision[:-1] + recall[:-1] + 1e-12)
)

best_idx = np.argmax(f1_values)
best_threshold = thresholds[best_idx]

oof_predictions = (
    oof_probabilities >= best_threshold
).astype(int)

# 4. Final evaluation
print("\n========== MODEL 05: 5-FOLD RESULTS ==========")

print("Best threshold:", round(best_threshold, 4))

print("Precision:", round(
    precision_score(y, oof_predictions, zero_division=0), 4
))

print("Recall:", round(
    recall_score(y, oof_predictions, zero_division=0), 4
))

print("F1:", round(
    f1_score(y, oof_predictions), 4
))

print("\nMODEL 05 COMPLETE!")
