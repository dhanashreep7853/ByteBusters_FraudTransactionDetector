
import pandas as pd
import numpy as np

from pathlib import Path
from catboost import CatBoostClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

DATA_DIR = Path(__file__).resolve().parent

# 1. Load all files
train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
sample = pd.read_csv(DATA_DIR / "sample_submission.csv")

print("Train:", train.shape)
print("Test:", test.shape)
print("Sample:", sample.shape)

# 2. Separate features and target
X = train.drop(columns=["fraud", "transaction_id"]).copy()
y = train["fraud"].astype(int)

X_test = test.drop(columns=["transaction_id"]).copy()

cat_cols = ["transaction_type", "device_type"]

# 3. Handle categorical missing values
for col in cat_cols:
    X[col] = X[col].fillna("Missing").astype(str)
    X_test[col] = X_test[col].fillna("Missing").astype(str)

# Ensure test columns match training columns and order
X_test = X_test[X.columns]

# 4. Best current CatBoost configuration: Config 5
model = CatBoostClassifier(
    iterations=203,
    depth=4,
    learning_rate=0.04,
    l2_leaf_reg=5,
    loss_function="Logloss",
    auto_class_weights="SqrtBalanced",
    random_seed=42,
    verbose=100,
    allow_writing_files=False
)

# 5. Train using all 8,000 labelled rows
print("\nTraining final model on all 8,000 rows...")

model.fit(
    X,
    y,
    cat_features=cat_cols
)

# 6. Predict fraud probabilities for test rows
print("\nPredicting test transactions...")

probabilities = model.predict_proba(X_test)[:, 1]

# Threshold selected from configuration 5 OOF results
BEST_THRESHOLD = 0.345998

predictions = (probabilities >= BEST_THRESHOLD).astype(int)

# 7. Build submission in exact sample format
submission = sample.copy()

assert list(submission.columns) == ["transaction_id", "fraud"]
assert submission["transaction_id"].equals(test["transaction_id"])

submission["fraud"] = predictions

# 8. Validate submission
assert len(submission) == len(test)
assert submission["fraud"].isin([0, 1]).all()
assert submission["fraud"].notna().all()

submission.to_csv(
    DATA_DIR / "predictions.csv",
    index=False
)

# Save probabilities separately for analysis
pd.DataFrame({
    "transaction_id": test["transaction_id"],
    "fraud_probability": probabilities,
    "predicted_fraud": predictions
}).to_csv(
    DATA_DIR / "test_prediction_analysis.csv",
    index=False
)

print("\n========== FINAL SUBMISSION ==========")
print("Total predictions:", len(submission))
print("Predicted fraud:", int(predictions.sum()))
print("Predicted legitimate:", int((predictions == 0).sum()))
print("Threshold:", BEST_THRESHOLD)
print("Columns:", list(submission.columns))
print("Saved: predictions.csv")
print("Saved: test_prediction_analysis.csv")

print("\nFirst five predictions:")
print(submission.head())
