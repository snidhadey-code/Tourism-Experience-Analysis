import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

BASE = Path(__file__).resolve().parent

df = pd.read_csv(BASE / "data/cleaned_tourism.csv")

models_dir = BASE / "models"
models_dir.mkdir(exist_ok=True)

categorical = [
    "Continent",
    "Region",
    "Country",
    "VisitMode",
    "Attraction",
    "AttractionType"
]

numerical = ["VisitYear", "VisitMonth"]

features = categorical + numerical

df = df.dropna(subset=["Rating", "UserId"])

X = df[features]
y = df["Rating"]

# Separate users across training,
# validation and test datasets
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
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=12,
        min_samples_leaf=10,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
}

results = []
best_rmse = float("inf")
best_name = None

for name, model in models.items():

    print("\nTraining:", name, flush=True)

    pipeline = Pipeline([
        ("preprocessor", preprocessing()),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = np.clip(
        pipeline.predict(X_val), 1, 5
    )

    mae = mean_absolute_error(
        y_val, predictions
    )

    rmse = np.sqrt(mean_squared_error(
        y_val, predictions
    ))

    r2 = r2_score(y_val, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2:", round(r2, 4))

    if rmse < best_rmse:
        best_rmse = rmse
        best_name = name

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("RMSE")

results_df.to_csv(
    models_dir / "regression_results.csv",
    index=False
)

# Retrain selected model
best_model = Pipeline([
    ("preprocessor", preprocessing()),
    ("model", models[best_name])
])

best_model.fit(X_dev, y_dev)

test_predictions = np.clip(
    best_model.predict(X_test), 1, 5
)

test_results = pd.DataFrame([{
    "Model": best_name,
    "MAE": mean_absolute_error(
        y_test, test_predictions
    ),
    "RMSE": np.sqrt(mean_squared_error(
        y_test, test_predictions
    )),
    "R2": r2_score(
        y_test, test_predictions
    )
}])

test_results.to_csv(
    models_dir / "regression_test_results.csv",
    index=False
)

joblib.dump(
    best_model,
    models_dir / "rating_model.pkl"
)

print("\n" + "=" * 50)
print("REGRESSION COMPLETED")
print(results_df.round(4))
print("\nBest Model:", best_name)
print("\nFinal Test Results:")
print(test_results.round(4))
print("Model saved successfully!")
print("=" * 50)