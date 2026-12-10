"""Run with Python after installing pandas, matplotlib, and scikit-learn."""

# Load and inspect the dataset
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split

# For Kaggle, add the CSV as an input. If needed, set csv_path to its exact path.
csv_path = Path("synthetic_credit_risk_dataset.csv")
if not csv_path.is_file():
    candidates = list(Path("/kaggle/input").rglob(csv_path.name))
    if len(candidates) != 1:
        raise FileNotFoundError("Set csv_path to the location of the supplied CSV.")
    csv_path = candidates[0]

credit = pd.read_csv(csv_path)
print(credit.head().to_string(index=False))
print("Rows and columns:", credit.shape)
print("Default counts (0 = no default, 1 = default):")
print(credit["loan_status"].value_counts().sort_index())
print("Missing values:", credit.isna().sum().sum())
print("Duplicate rows:", credit.duplicated().sum())

# Match the paper's stratified split. Neither engine learns from the development rows.
_, test = train_test_split(
    credit, test_size=0.25, random_state=42, stratify=credit["loan_status"]
)
actual = test["loan_status"]
applicants = list(test.drop(columns="loan_status").itertuples(index=False))

# Define the shared rules
# Each function checks one fact only when the engine asks for it.
FACT_CHECKS = {
    "high_dti": lambda row: row.debt_to_income_ratio >= 0.40,
    "prior_default": lambda row: row.previous_default == 1,
    "short_employment": lambda row: row.employment_years < 1,
    "high_interest": lambda row: row.interest_rate_pct >= 16,
    "high_loan_income": lambda row: row.loan_amount / row.annual_income >= 0.45,
}
RISK_FACTS = tuple(FACT_CHECKS)

# Each pair represents IF both facts are true THEN high_risk.
KNOWLEDGE_BASE = tuple(combinations(RISK_FACTS, 2))


def base_fact_is_true(record, fact):
    return FACT_CHECKS[fact](record)

# Forward chaining
def forward_chaining(record):
    """Infer from input facts through productions to the high_risk conclusion."""
    working_memory = set()
    atomic_checks = 0
    production_checks = 0
    # Data-driven fact derivation: evaluate all five premises.
    for name in RISK_FACTS:
        atomic_checks += 1
        if base_fact_is_true(record, name):
            working_memory.add(name)
    # Exhaustively fire compatible productions and update working memory.
    for left, right in KNOWLEDGE_BASE:
        production_checks += 1
        if left in working_memory and right in working_memory:
            working_memory.add("high_risk")
    if "high_risk" not in working_memory:
        working_memory.add("not_high_risk")
    return int("high_risk" in working_memory), atomic_checks, production_checks

# Backward chaining
def backward_chaining(record):
    """Try to prove the goal high_risk by proving its rule-premise subgoals."""
    remembered = {}
    atomic_checks = 0
    production_checks = 0

    def prove_atom(name):
        nonlocal atomic_checks
        if name not in remembered:
            atomic_checks += 1
            remembered[name] = base_fact_is_true(record, name)
        return remembered[name]

    # Goal-driven proof: any one of the ten AND productions suffices.
    for left, right in KNOWLEDGE_BASE:
        production_checks += 1
        if prove_atom(left) and prove_atom(right):
            return 1, atomic_checks, production_checks
    # Closed-world assumption: failure to prove high_risk -> not_high_risk.
    return 0, atomic_checks, production_checks

# Compare predictions and rule checks
predictions = {}
scores = {}
matrices = {}

for name, engine in (
    ("Forward chaining", forward_chaining),
    ("Backward chaining", backward_chaining),
):
    results = [engine(row) for row in applicants]
    predicted, atomic_checks, production_checks = zip(*results)
    predictions[name] = predicted
    scores[name] = {
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(actual, predicted, zero_division=0),
        "Recall": recall_score(actual, predicted, zero_division=0),
        "F1": f1_score(actual, predicted, zero_division=0),
        "Mean atomic checks": sum(atomic_checks) / len(results),
        "Mean production checks": sum(production_checks) / len(results),
    }
    matrices[name] = confusion_matrix(actual, predicted, labels=[0, 1])

print(pd.DataFrame(scores).round(4))
print("Identical predictions:", predictions["Forward chaining"] == predictions["Backward chaining"])
for name, matrix in matrices.items():
    print(name)
    print(matrix)

# Plot the confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
largest_count = max(matrix.max() for matrix in matrices.values())
for axis, (name, matrix) in zip(axes, matrices.items()):
    chart = ConfusionMatrixDisplay(matrix, display_labels=["0", "1"])
    chart.plot(
        ax=axis, cmap="Blues", colorbar=False, values_format="d",
        im_kw={"vmin": 0, "vmax": largest_count},
    )
    axis.set_title(name)
    axis.set_xlabel("Predicted risk (0 = not high risk, 1 = high risk)")
    axis.set_ylabel("Actual default (0 = no, 1 = yes)")
fig.savefig("confusion_matrices.png", dpi=200)
plt.show()
