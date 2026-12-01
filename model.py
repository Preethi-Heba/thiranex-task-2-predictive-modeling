import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay,
)
from pathlib import Path

# Load the dataset
df = pd.read_csv("data/supermarket_sales.csv")

# Create a binary target: 1 = rating 8 or above, 0 = below 8
df["High Rating"] = (df["Rating"] >= 8).astype(int)

# Use transaction details as input features
features = [
    "Branch", "City", "Customer type", "Gender", "Product line",
    "Unit price", "Quantity", "Payment"
]
X = df[features]
y = df["High Rating"]

# Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Convert text categories into numbers for the model
categorical_features = X.select_dtypes(include="object").columns
preprocessor = ColumnTransformer(
    transformers=[
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

# Build and train the Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100, random_state=42, class_weight="balanced"
    ))
])

model.fit(X_train, y_train)

# Predict test results
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Evaluate the model
print("Test accuracy:", round(accuracy_score(y_test, y_pred), 3))
print("\nClassification report:")
print(classification_report(y_test, y_pred, zero_division=0))
print("ROC-AUC:", round(roc_auc_score(y_test, y_prob), 3))

# Save evaluation charts
Path("outputs").mkdir(exist_ok=True)

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred,
    display_labels=["Rating < 8", "Rating >= 8"],
    cmap="Blues"
)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png")
plt.close()

RocCurveDisplay.from_predictions(y_test, y_prob)
plt.title("ROC Curve")
plt.tight_layout()
plt.savefig("outputs/roc_curve.png")
plt.close()

print("\nCharts saved in the outputs folder.")
