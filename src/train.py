"""Tune, track and save the SuperKart sales forecasting model.

Run from the repository root:  python src/train.py
Reads  : data/processed/train.csv, data/processed/test.csv  (workflow artifact)
Writes : model/superkart_sales_model.joblib, model/metrics.json, mlruns/ (MLflow database + artifacts)
"""
import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

DATA_DIR = Path(os.getenv("DATA_DIR", "data/processed"))
MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "superkart_sales_model.joblib"
TARGET = "Product_Store_Sales_Total"
RANDOM_STATE = 42

NUMERIC = ["Product_Weight", "Product_Allocated_Area", "Product_MRP", "Store_Establishment_Year"]
CATEGORICAL = ["Product_Sugar_Content", "Product_Type", "Store_Size",
               "Store_Location_City_Type", "Store_Type", "Product_Id_Prefix"]

# Hyperparameter grid (keys use the pipeline step prefix "model__")
PARAM_GRID = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [3, 5, 7],
    "model__learning_rate": [0.05, 0.1],
    "model__subsample": [0.8, 1.0],
    "model__colsample_bytree": [0.8, 1.0],
}


def build_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer([
        ("num", "passthrough", NUMERIC),   # tree models do not need scaling
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    model = XGBRegressor(objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=-1)
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def evaluate(model, X, y) -> dict:
    pred = model.predict(X)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "mae": float(mean_absolute_error(y, pred)),
        "r2": float(r2_score(y, pred)),
        "mape": float(mean_absolute_percentage_error(y, pred)),
    }


def main() -> None:
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    X_train, y_train = train[NUMERIC + CATEGORICAL], train[TARGET]
    X_test, y_test = test[NUMERIC + CATEGORICAL], test[TARGET]
    print(f"Train: {X_train.shape}  Test: {X_test.shape}")

    # MLflow tracking: SQLite database + artifact folder, both inside mlruns/
    Path("mlruns").mkdir(exist_ok=True)
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlruns/mlflow.db"))
    exp_name = "superkart-sales-forecasting"
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=Path("mlruns/artifacts").resolve().as_uri())
    mlflow.set_experiment(exp_name)

    with mlflow.start_run(run_name="xgboost-gridsearch") as parent:
        search = GridSearchCV(
            build_pipeline(), PARAM_GRID,
            cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
            scoring="neg_root_mean_squared_error", n_jobs=-1, refit=True,
        )
        search.fit(X_train, y_train)

        # Log every tuned parameter combination as a nested run
        res = search.cv_results_
        for i, params in enumerate(res["params"]):
            with mlflow.start_run(run_name=f"candidate-{i:02d}", nested=True):
                mlflow.log_params({k.replace("model__", ""): v for k, v in params.items()})
                mlflow.log_metric("cv_rmse", -res["mean_test_score"][i])
                mlflow.log_metric("cv_rmse_std", res["std_test_score"][i])
        print(f"Logged {len(res['params'])} parameter combinations to MLflow")

        best = search.best_estimator_
        best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        train_m = evaluate(best, X_train, y_train)
        test_m = evaluate(best, X_test, y_test)

        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("best_cv_rmse", -search.best_score_)
        mlflow.log_metrics({f"train_{k}": v for k, v in train_m.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_m.items()})

        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(best, MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH), artifact_path="model")

        summary = {"run_id": parent.info.run_id, "best_params": best_params,
                   "best_cv_rmse": -search.best_score_, "train": train_m, "test": test_m}
        (MODEL_DIR / "metrics.json").write_text(json.dumps(summary, indent=2, default=float))

    print("Best parameters:", best_params)
    print(f"Best CV RMSE   : {-search.best_score_:.2f}")
    print(pd.DataFrame({"train": train_m, "test": test_m}).round(4).to_string())
    print(f"Saved best model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
