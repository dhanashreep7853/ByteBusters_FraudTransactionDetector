
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent

# Load original test data and generated predictions
test = pd.read_csv(BASE / "test.csv")
analysis = pd.read_csv(BASE / "test_prediction_analysis.csv")
submission = pd.read_csv(BASE / "predictions.csv")

# Verify all files have matching transaction IDs
assert test["transaction_id"].equals(
    analysis["transaction_id"]
), "Transaction IDs do not match!"

assert test["transaction_id"].equals(
    submission["transaction_id"]
), "Submission IDs do not match!"

# Start with every original test transaction and its details
complete = test.copy()

# Add prediction probability and predicted fraud label
complete = complete.merge(
    analysis[["transaction_id", "fraud_probability"]],
    on="transaction_id",
    validate="one_to_one"
)

complete = complete.merge(
    submission[["transaction_id", "fraud"]],
    on="transaction_id",
    validate="one_to_one"
)

# Add readable detection status
complete["detection_status"] = complete["fraud"].map({
    1: "FRAUD DETECTED",
    0: "LEGITIMATE"
})

# Add percentage for easy interpretation
complete["fraud_probability_percent"] = (
    complete["fraud_probability"] * 100
).round(2)

# Reorder useful columns first
first_columns = [
    "transaction_id",
    "fraud",
    "detection_status",
    "fraud_probability",
    "fraud_probability_percent"
]

other_columns = [
    col for col in complete.columns
    if col not in first_columns
]

complete = complete[first_columns + other_columns]

# Save the complete report
output_path = BASE / "complete_fraud_detection.csv"

complete.to_csv(output_path, index=False)

# Final verification
print("\n========== COMPLETE FRAUD REPORT ==========")
print("Total transactions:", len(complete))
print("Fraud detected:", int((complete["fraud"] == 1).sum()))
print("Legitimate:", int((complete["fraud"] == 0).sum()))
print("Total columns:", len(complete.columns))
print("Missing predictions:", int(complete["fraud"].isna().sum()))

print("\nFirst 10 results:")
print(complete.head(10).to_string(index=False))

print("\nFile successfully created:")
print(output_path)
