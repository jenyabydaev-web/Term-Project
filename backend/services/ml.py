from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TRAIN_URL = "https://raw.githubusercontent.com/wesm/pydata-book/3rd-edition/datasets/titanic/train.csv"
BASELINE_URL = "https://raw.githubusercontent.com/wesm/pydata-book/3rd-edition/datasets/titanic/genderclassmodel.csv"
TEST_URL = "https://raw.githubusercontent.com/wesm/pydata-book/3rd-edition/datasets/titanic/test.csv"

TITLE_MAP = {
    "Mr": "Mr", "Mrs": "Mrs", "Miss": "Miss", "Master": "Master",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs",
    "Lady": "Rare", "Countess": "Rare", "Capt": "Rare", "Col": "Rare",
    "Don": "Rare", "Dona": "Rare", "Dr": "Rare", "Major": "Rare",
    "Rev": "Rare", "Sir": "Rare", "Jonkheer": "Rare",
}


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


def load_titanic_test() -> pd.DataFrame:
    local = DATA_DIR / "test.csv"
    if local.exists():
        return pd.read_csv(local)
    return pd.read_csv(TEST_URL)


def _prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    features = data.drop(
        columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"],
        errors="ignore",
    ).copy()
    if "Name" in data.columns:
        extracted = data["Name"].astype(str).str.extract(r",\s*([A-Za-z]+)\.", expand=False)
        features["Title"] = extracted.map(TITLE_MAP).fillna("Rare")
    elif "Title" in features.columns:
        features["Title"] = features["Title"].map(TITLE_MAP).fillna(features["Title"])

    if {"SibSp", "Parch"}.issubset(features.columns):
        family_size = features["SibSp"].fillna(0) + features["Parch"].fillna(0) + 1
        features["FamilySize"] = family_size
        features["IsAlone"] = family_size.eq(1).astype(int)
    if {"Fare", "FamilySize"}.issubset(features.columns):
        features["FarePerPerson"] = features["Fare"] / features["FamilySize"].clip(lower=1)
    return features


def _preprocessor(features: pd.DataFrame) -> ColumnTransformer:
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = features.select_dtypes(exclude="number").columns.tolist()
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical),
    ])


def _candidate_models() -> dict[str, object]:
    return {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=1
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=42,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            eval_metric="logloss", random_state=42, n_jobs=1,
        ),
    }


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
    features = _prepare_features(data)
    candidates = _candidate_models()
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
        model = make_pipeline(_preprocessor(features), estimator)
        fold_results = cross_validate(
            model, features, target, cv=cv, scoring=scoring, n_jobs=1, error_score="raise"
        )
        row = {"Model": name}
        row.update({metric: fold_results[f"test_{metric}"].mean() for metric in scoring})
        row.update({
            f"{metric} SD": fold_results[f"test_{metric}"].std(ddof=1)
            for metric in ("F1", "AUROC", "PR-AUC")
        })
        rows.append(row)
    return pd.DataFrame(rows).round(4).sort_values("F1", ascending=False).reset_index(drop=True)


def cross_validated_diagnostics(
    data: pd.DataFrame,
    model_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Create ROC, precision-recall, and confusion-matrix diagnostics from out-of-fold predictions."""
    candidates = _candidate_models()
    if model_name not in candidates:
        raise ValueError(f"Unknown model: {model_name}")

    target = data["Survived"].astype(int)
    features = _prepare_features(data)
    model = make_pipeline(_preprocessor(features), candidates[model_name])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probabilities = cross_val_predict(
        model, features, target, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    matrix = confusion_matrix(target, predictions, labels=[0, 1])
    confusion = pd.DataFrame(
        matrix,
        index=["Actual: did not survive", "Actual: survived"],
        columns=["Predicted: did not survive", "Predicted: survived"],
    )

    false_positive_rate, true_positive_rate, _ = roc_curve(target, probabilities)
    roc_data = pd.DataFrame({
        "False positive rate": false_positive_rate,
        "True positive rate": true_positive_rate,
        "Random baseline": false_positive_rate,
    })
    precision, recall, _ = precision_recall_curve(target, probabilities)
    pr_data = pd.DataFrame({
        "Recall": recall,
        "Precision": precision,
        "No-skill baseline": float(target.mean()),
    }).sort_values("Recall")

    metrics = {
        "OOF ROC-AUC": float(roc_auc_score(target, probabilities)),
        "OOF PR-AUC": float(average_precision_score(target, probabilities)),
        "OOF F1 at 0.50 threshold": float(f1_score(target, predictions)),
    }
    return confusion, roc_data, pr_data, metrics


def model_feature_importance(model, top_n: int = 12) -> pd.DataFrame:
    """Return global feature importance for a fitted pipeline, when supported by its estimator."""
    estimator = model[-1]
    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        values = np.abs(np.asarray(estimator.coef_, dtype=float)).mean(axis=0)
    else:
        return pd.DataFrame(columns=["Feature", "Importance"])

    try:
        names = model[0].get_feature_names_out()
    except (AttributeError, ValueError):
        return pd.DataFrame(columns=["Feature", "Importance"])
    if len(names) != len(values):
        return pd.DataFrame(columns=["Feature", "Importance"])

    return (
        pd.DataFrame({"Feature": names, "Importance": values})
        .sort_values("Importance", ascending=False)
        .head(top_n)
        .sort_values("Importance")
        .reset_index(drop=True)
    )


def tune_xgboost(data: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Tune a small XGBoost search space and report the best 5-fold result."""
    target = data["Survived"].astype(int)
    features = _prepare_features(data)
    pipeline = make_pipeline(
        _preprocessor(features),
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


def fit_best_predictor(data: pd.DataFrame) -> tuple[str, object]:
    """Select the highest-F1 5-fold candidate and fit it on all labeled rows."""
    results = compare_models(data)
    selected_name = str(results.iloc[0]["Model"])
    features = _prepare_features(data)
    target = data["Survived"].astype(int)
    estimator = _candidate_models()[selected_name]
    model = make_pipeline(_preprocessor(features), estimator)
    model.fit(features, target)
    return selected_name, model


def predict_survival(model, passenger: dict[str, object]) -> tuple[int, float]:
    row = _prepare_features(pd.DataFrame([passenger]))
    probability = float(model.predict_proba(row)[0, 1])
    return int(probability >= 0.5), probability


def compare_test_predictions_to_baseline(
    train_data: pd.DataFrame,
) -> tuple[dict[str, str | float | int], pd.DataFrame]:
    test_data = load_titanic_test()
    baseline = load_genderclass_baseline()
    if "Survived" not in baseline.columns:
        raise ValueError("genderclassmodel.csv must contain a Survived prediction column.")
    if len(test_data) != len(baseline):
        raise ValueError("test.csv and genderclassmodel.csv have different row counts.")
    model_name, model = fit_best_predictor(train_data)
    predictions = model.predict(_prepare_features(test_data)).astype(int)
    reference = baseline["Survived"].astype(int).to_numpy()
    agreement = float((predictions == reference).mean())
    comparison = pd.DataFrame({
        "PassengerId": test_data.get("PassengerId", pd.Series(range(1, len(test_data) + 1))),
        "Selected model prediction": predictions,
        "Gender/class baseline": reference,
        "Same prediction": predictions == reference,
    })
    summary = {
        "Selected model": model_name,
        "Rows compared": int(len(test_data)),
        "Agreement with baseline": agreement,
        "Selected model survival share": float(predictions.mean()),
        "Baseline survival share": float(reference.mean()),
    }
    return summary, comparison

