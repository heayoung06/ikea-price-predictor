from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path(__file__).with_name("ikea.csv")
MODEL_PATH = Path(__file__).with_name("ikea_model.joblib")
FEATURES = ["category", "depth", "height", "width", "designer"]
NUMERIC_FEATURES = ["depth", "height", "width"]
CATEGORICAL_FEATURES = ["category", "designer"]


def make_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        # GradientBoostingRegressor requires dense input.
        sparse_threshold=0,
    )


def load_data(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)
    required_columns = set(FEATURES + ["price"])
    missing_columns = sorted(required_columns.difference(data.columns))
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_columns)}")

    features = data[FEATURES].copy()
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    for column in CATEGORICAL_FEATURES:
        features[column] = features[column].astype("string").str.strip()
        features[column] = features[column].replace("", pd.NA)

    price = pd.to_numeric(data["price"], errors="coerce")
    valid_rows = price.notna() & np.isfinite(price) & (price >= 0)
    features = features.loc[valid_rows]
    target = np.log1p(price.loc[valid_rows])

    if len(features) < 4:
        raise ValueError(
            "At least four rows with valid, non-negative prices are required "
            "for the test split and 3-fold cross-validation."
        )

    return features, target


def main() -> None:
    features, target = load_data(DATA_PATH)
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    print("Test R² scores (target: log1p(price))")
    scores = {}
    for name, estimator in models.items():
        model = Pipeline(
            steps=[("preprocessor", make_preprocessor()), ("model", estimator)]
        )
        model.fit(x_train, y_train)
        score = r2_score(y_test, model.predict(x_test))
        scores[name] = score
        print(f"{name}: {score:.4f}")

    search_model = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            (
                "model",
                RandomForestRegressor(random_state=42, n_jobs=1),
            ),
        ]
    )
    parameter_grid = {
        "model__n_estimators": [100, 300],
        "model__max_depth": [None, 20],
    }
    search = GridSearchCV(
        estimator=search_model,
        param_grid=parameter_grid,
        cv=3,
        scoring="r2",
        n_jobs=-1,
    )
    search.fit(x_train, y_train)
    tuned_model = search.best_estimator_
    baseline_score = scores["Random Forest"]
    tuned_score = r2_score(y_test, tuned_model.predict(x_test))

    print("\nRandom Forest tuning (test R², target: log1p(price))")
    print(f"Before tuning: {baseline_score:.4f}")
    print(f"After tuning:  {tuned_score:.4f}")
    print(f"Best parameters: {search.best_params_}")

    joblib.dump(tuned_model, MODEL_PATH)
    print(f"Saved tuned model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
