from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.model_selection import RandomizedSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TRAIN_URL = "https://raw.githubusercontent.com/wesm/pydata-book/3rd-edition/datasets/titanic/train.csv"
BASELINE_URL = "https://raw.githubusercontent.com/wesm/pydata-book/3rd-edition/datasets/titanic/genderclassmodel.csv"


def load_titanic() -> pd.DataFrame:
    local = DATA_DIR / "train.csv"
    if local.exists():
        return pd.read_csv(local)
    return pd.read_csv(TRAIN_URL)


def load_genderclass_baseline() -> pd.DataFrame:
    local = DATA_DIR / "genderclassmodel.csv"
    if local.exists():
        return pd.read_csv(local)
    return pd.read_csv(BASELINE_URL)


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Column": data.columns,
        "Type": [str(data[column].dtype) for column in data.columns],
        "Missing": [int(data[column].isna().sum()) for column in data.columns],
        "Missing (%)": [round(data[column].isna().mean() * 100, 1) for column in data.columns],
        "Unique": [int(data[column].nunique(dropna=True)) for column in data.columns],
    })


def compare_models(data: pd.DataFrame) -> pd.DataFrame:
    target = data["Survived"].astype(int)
    features = data.drop(columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"], errors="ignore")
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = features.select_dtypes(exclude="number").columns.tolist()

    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])
    candidates = {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=42, n_jobs=1,
        ),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "Recall": "recall",
        "Precision": "precision",
        "F1": "f1",
        "AUROC": "roc_auc",
        "PR-AUC": "average_precision",
    }
    rows = []
    for name, estimator in candidates.items():
        model = make_pipeline(preprocess, estimator)
        fold_results = cross_validate(
            model, features, target, cv=cv, scoring=scoring, n_jobs=1, error_score="raise"
        )
        row = {"Model": name}
        row.update({metric: fold_results[f"test_{metric}"].mean() for metric in scoring})
        rows.append(row)
    return pd.DataFrame(rows).round(4).sort_values("F1", ascending=False).reset_index(drop=True)


def tune_xgboost(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Tune a small XGBoost search space and report the best 5-fold result."""
    target = data["Survived"].astype(int)
    features = data.drop(columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"], errors="ignore")
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = features.select_dtypes(exclude="number").columns.tolist()
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])
    pipeline = make_pipeline(
        preprocess,
        XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=1),
    )
    parameter_options = {
        "xgbclassifier__n_estimators": [100, 200, 300],
        "xgbclassifier__max_depth": [2, 3, 4, 5],
        "xgbclassifier__learning_rate": [0.03, 0.05, 0.1],
        "xgbclassifier__subsample": [0.8, 0.9, 1.0],
        "xgbclassifier__colsample_bytree": [0.8, 0.9, 1.0],
    }
    scoring = {
        "Recall": "recall",
        "Precision": "precision",
        "F1": "f1",
        "AUROC": "roc_auc",
        "PR-AUC": "average_precision",
    }
    search = RandomizedSearchCV(
        pipeline,
        param_distributions=parameter_options,
        n_iter=12,
        scoring=scoring,
        refit="F1",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        random_state=42,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(features, target)
    best_index = search.best_index_
    metrics = {metric: round(float(search.cv_results_[f"mean_test_{metric}"][best_index]), 4) for metric in scoring}
    result = pd.DataFrame([{"Model": "XGBoost tuned", **metrics}])
    return result, search.best_params_


