import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

df = pd.read_csv("set6_dry_bean.csv")
print("\nDATASET SHAPE:", df.shape)
print("\nDATA TYPES:\n", df.dtypes)
print("\nSTATISTICS:\n", df.describe())
print("\nMISSING VALUES:\n", df.isnull().sum())
print("\nDUPLICATES:", df.duplicated().sum())
print("\nCLASS DISTRIBUTION:\n", df["class"].value_counts())

df = df.drop_duplicates()
X = df.drop("class", axis=1)
y = df["class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "RandomForest": RandomForestClassifier(
        n_estimators=150, random_state=42, class_weight="balanced"
    ),
    "SVM": SVC(kernel="rbf", C=1.0, class_weight="balanced")
}

mlflow.set_tracking_uri("file:./mlruns")
mlflow.set_experiment("Dry_Bean_Classification")

best_score = -1
best_model = None
best_name = ""

for name, classifier in models.items():
    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="weighted", zero_division=0)
    recall = recall_score(y_test, predictions, average="weighted", zero_division=0)
    f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)

    print("\n==========", name, "==========")
    print("Accuracy:", accuracy)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1 Score:", f1)
    print("\nClassification Report:\n", classification_report(y_test, predictions, zero_division=0))
    print("Confusion Matrix:\n", confusion_matrix(y_test, predictions))

    pd.DataFrame(
        confusion_matrix(y_test, predictions),
        index=pipeline.classes_,
        columns=pipeline.classes_
    ).to_csv(f"results/{name}_confusion_matrix.csv")

    with mlflow.start_run(run_name=name):
        mlflow.log_param("model", name)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision_weighted", precision)
        mlflow.log_metric("recall_weighted", recall)
        mlflow.log_metric("f1_weighted", f1)
        mlflow.sklearn.log_model(
    pipeline,
    name="model",
    serialization_format="cloudpickle"
)
    if f1 > best_score:
        best_score = f1
        best_model = pipeline
        best_name = name

joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(list(X.columns), "models/feature_names.pkl")

print("\nBEST MODEL:", best_name)
print("BEST F1 SCORE:", best_score)
print("MODEL SAVED: models/best_model.pkl")
print("\nML PIPELINE COMPLETED SUCCESSFULLY")
