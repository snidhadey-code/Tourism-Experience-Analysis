import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE / "data/cleaned_tourism.csv"
)

models_dir = BASE / "models"
models_dir.mkdir(exist_ok=True)

categorical = [
    "Continent",
    "Region",
    "Country",
    "Attraction",
    "AttractionType"
]

numerical = [
    "VisitYear",
    "VisitMonth"
]

features = categorical + numerical

df = df.dropna(
    subset=["VisitMode", "UserId"]
)

X = df[features]
y = df["VisitMode"]

split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

dev_idx, test_idx = next(
    split.split(X, y, groups=df["UserId"])
)

X_dev = X.iloc[dev_idx]
y_dev = y.iloc[dev_idx]

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]

train_idx, val_idx = next(
    split.split(
        X_dev,
        y_dev,
        groups=df["UserId"].iloc[dev_idx]
    )
)

X_train = X_dev.iloc[train_idx]
y_train = y_dev.iloc[train_idx]

X_val = X_dev.iloc[val_idx]
y_val = y_dev.iloc[val_idx]

def preprocessing():
    return ColumnTransformer([
        ("cat", Pipeline([
            ("imputer", SimpleImputer(
                strategy="constant",
                fill_value="Unknown"
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ]), categorical),

        ("num", SimpleImputer(
            strategy="median"
        ), numerical)
    ])

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

def evaluate(name, actual, predicted):
    return {
        "Model": name,
        "Accuracy": accuracy_score(
            actual, predicted
        ),
        "Precision": precision_score(
            actual, predicted,
            average="macro",
            zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted,
            average="macro",
            zero_division=0
        ),
        "F1": f1_score(
            actual, predicted,
            average="macro",
            zero_division=0
        )
    }

results = []

best_score = -1
best_name = None

for name, model in models.items():

    print("\nTraining:", name, flush=True)

    pipeline = Pipeline([
        ("preprocessor", preprocessing()),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    result = evaluate(
        name, y_val, predictions
    )

    results.append(result)

    print("Accuracy:", round(
        result["Accuracy"], 4
    ))

    print("Macro F1:", round(
        result["F1"], 4
    ))

    if result["F1"] > best_score:
        best_score = result["F1"]
        best_name = name

results_df = pd.DataFrame(results)
results_df = results_df.sort_values(
    "F1", ascending=False
)

results_df.to_csv(
    models_dir / "classification_results.csv",
    index=False
)

best_model = Pipeline([
    ("preprocessor", preprocessing()),
    ("model", models[best_name])
])

best_model.fit(X_dev, y_dev)

predictions = best_model.predict(X_test)

test_results = pd.DataFrame([
    evaluate(
        best_name,
        y_test,
        predictions
    )
])

test_results.to_csv(
    models_dir / "classification_test_results.csv",
    index=False
)

report = classification_report(
    y_test,
    predictions,
    zero_division=0
)

with open(
    models_dir / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

labels = best_model.classes_

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

pd.DataFrame(
    cm,
    index=labels,
    columns=labels
).to_csv(
    models_dir / "confusion_matrix.csv"
)

joblib.dump(
    best_model,
    models_dir / "visit_mode_model.pkl"
)

print("\n" + "=" * 50)
print("CLASSIFICATION COMPLETED")
print(results_df.round(4))
print("\nBest Model:", best_name)
print("\nFinal Test Results:")
print(test_results.round(4))
print("\nClassification Report:")
print(report)
print("Model saved successfully!")
print("=" * 50)