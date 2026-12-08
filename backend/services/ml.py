from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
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


ENGINEERED_FEATURE_GROUPS = {
    "family": ("FamilySize", "IsAlone", "FamilyGroup"),
    "cabin": ("HasCabin", "CabinDeck"),
    "fare": ("FarePerPerson",),
}


def _prepare_features(
    data: pd.DataFrame,
    feature_groups: set[str] | None = None,
) -> pd.DataFrame:
    """Create row-level Titanic features; groups=None includes all engineered groups."""
    selected_groups = set(ENGINEERED_FEATURE_GROUPS) if feature_groups is None else set(feature_groups)
    unknown_groups = selected_groups - set(ENGINEERED_FEATURE_GROUPS)
    if unknown_groups:
        raise ValueError(f"Unknown engineered feature groups: {sorted(unknown_groups)}")

    features = data.drop(
        columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin", "CabinDeck"],
        errors="ignore",
    ).copy()
    if "Name" in data.columns:
        extracted = data["Name"].astype(str).str.extract(r",\s*([A-Za-z]+)\.", expand=False)
        features["Title"] = extracted.map(TITLE_MAP).fillna("Rare")
    elif "Title" in features.columns:
        features["Title"] = features["Title"].map(TITLE_MAP).fillna(features["Title"])

    family_size = None
    if {"SibSp", "Parch"}.issubset(features.columns):
        family_size = features["SibSp"].fillna(0) + features["Parch"].fillna(0) + 1
        if "family" in selected_groups:
            features["FamilySize"] = family_size
            features["IsAlone"] = family_size.eq(1).astype(int)
            features["FamilyGroup"] = pd.cut(
                family_size,
                bins=[0, 1, 4, np.inf],
                labels=["Solo", "Small family", "Large family"],
            ).astype(str)
        if "fare" in selected_groups and "Fare" in features.columns:
            features["FarePerPerson"] = features["Fare"] / family_size.clip(lower=1)

    if "cabin" in selected_groups:
        if "Cabin" in data.columns:
            cabins = data["Cabin"].fillna("").astype(str).str.strip()
            first_cabin = cabins.str.split().str[0]
            features["HasCabin"] = cabins.ne("").astype(int)
            features["CabinDeck"] = first_cabin.str[0].str.upper().fillna("Unknown")
        elif "CabinDeck" in data.columns:
            cabin_deck = data["CabinDeck"].fillna("Unknown").astype(str)
            features["CabinDeck"] = cabin_deck
            features["HasCabin"] = cabin_deck.ne("Unknown").astype(int)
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
        "Logistic Regression (balanced)": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=250, class_weight="balanced_subsample",
            min_samples_leaf=2, random_state=42, n_jobs=1,
        ),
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



def compare_feature_ablation(data: pd.DataFrame, model_name: str) -> pd.DataFrame:
    """Compare engineered feature groups with one fixed classifier and identical folds."""
    candidates = _candidate_models()
    if model_name not in candidates:
        raise ValueError(f"Unknown model: {model_name}")

    target = data["Survived"].astype(int)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"F1": "f1", "ROC-AUC": "roc_auc", "PR-AUC": "average_precision"}
    variants = [
        ("Base features", set()),
        ("Base + family", {"family"}),
        ("Base + cabin", {"cabin"}),
        ("Base + fare/person", {"fare"}),
        ("All engineered groups", set(ENGINEERED_FEATURE_GROUPS)),
    ]
    rows = []
    for label, groups in variants:
        features = _prepare_features(data, feature_groups=groups)
        pipeline = make_pipeline(_preprocessor(features), candidates[model_name])
        fold_scores = cross_validate(
            pipeline,
            features,
            target,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        rows.append({
            "Feature set": label,
            "Fixed model": model_name,
            "Mean F1": float(fold_scores["test_F1"].mean()),
            "F1 SD": float(fold_scores["test_F1"].std(ddof=1)),
            "Mean ROC-AUC": float(fold_scores["test_ROC-AUC"].mean()),
            "Mean PR-AUC": float(fold_scores["test_PR-AUC"].mean()),
        })

    result = pd.DataFrame(rows)
    baseline_f1 = float(result.loc[result["Feature set"].eq("Base features"), "Mean F1"].iloc[0])
    result["F1 change vs base"] = result["Mean F1"] - baseline_f1
    return result.round(4)


def nested_model_selection_cv(data: pd.DataFrame) -> pd.DataFrame:
    """Estimate model-selection performance with an untouched outer fold."""
    target = data["Survived"].astype(int)
    features = _prepare_features(data)
    candidates = _candidate_models()
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=2026)
    rows = []

    for fold_number, (train_index, test_index) in enumerate(outer_cv.split(features, target), start=1):
        train_features = features.iloc[train_index].copy()
        test_features = features.iloc[test_index].copy()
        train_target = target.iloc[train_index]
        test_target = target.iloc[test_index]
        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=2026 + fold_number)

        inner_f1 = {}
        for name, estimator in candidates.items():
            candidate = make_pipeline(_preprocessor(train_features), estimator)
            scores = cross_validate(
                candidate,
                train_features,
                train_target,
                cv=inner_cv,
                scoring="f1",
                n_jobs=1,
                error_score="raise",
            )["test_score"]
            inner_f1[name] = float(np.mean(scores))

        selected_name = max(inner_f1, key=inner_f1.get)
        selected_model = make_pipeline(
            _preprocessor(train_features),
            candidates[selected_name],
        )
        selected_model.fit(train_features, train_target)
        predictions = selected_model.predict(test_features)
        probabilities = selected_model.predict_proba(test_features)[:, 1]

        rows.append({
            "Outer fold": fold_number,
            "Selected model": selected_name,
            "Inner CV F1": inner_f1[selected_name],
            "Outer F1": f1_score(test_target, predictions, zero_division=0),
            "Outer precision": precision_score(test_target, predictions, zero_division=0),
            "Outer recall": recall_score(test_target, predictions, zero_division=0),
            "Outer ROC-AUC": roc_auc_score(test_target, probabilities),
            "Outer PR-AUC": average_precision_score(test_target, probabilities),
            "Outer Brier score": brier_score_loss(test_target, probabilities),
        })

    return pd.DataFrame(rows).round(4)

def cross_validated_diagnostics(
    data: pd.DataFrame,
    model_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Create out-of-fold probabilities and diagnostics for an unbiased fold-level view."""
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

    out_of_fold = pd.DataFrame({
        "Actual": target.to_numpy(),
        "Survival probability": probabilities,
    })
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

    observed, predicted = calibration_curve(
        target, probabilities, n_bins=8, strategy="quantile"
    )
    calibration_data = pd.DataFrame({
        "Mean predicted probability": predicted,
        "Observed survival rate": observed,
        "Ideal calibration": predicted,
    })

    metrics = {
        "OOF ROC-AUC": float(roc_auc_score(target, probabilities)),
        "OOF PR-AUC": float(average_precision_score(target, probabilities)),
        "OOF Brier score": float(brier_score_loss(target, probabilities)),
    }
    return out_of_fold, roc_data, pr_data, calibration_data, metrics


def evaluate_oof_threshold(
    out_of_fold: pd.DataFrame,
    threshold: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Report confusion counts and classification scores at a chosen probability threshold."""
    target = out_of_fold["Actual"].astype(int).to_numpy()
    probabilities = out_of_fold["Survival probability"].to_numpy()
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(target, predictions, labels=[0, 1])
    confusion = pd.DataFrame(
        matrix,
        index=["Actual: did not survive", "Actual: survived"],
        columns=["Predicted: did not survive", "Predicted: survived"],
    )
    metrics = {
        "F1": float(f1_score(target, predictions, zero_division=0)),
        "Precision": float(precision_score(target, predictions, zero_division=0)),
        "Recall": float(recall_score(target, predictions, zero_division=0)),
        "Accuracy": float(accuracy_score(target, predictions)),
    }
    return confusion, metrics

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
        "xgbclassifier__scale_pos_weight": [0.8, 1.0, 1.25, 1.5],
        "xgbclassifier__min_child_weight": [1, 3, 5],
        "xgbclassifier__reg_lambda": [0.5, 1.0, 2.0, 5.0],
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


def predict_survival(
    model,
    passenger: dict[str, object],
    threshold: float = 0.5,
) -> tuple[int, float]:
    row = _prepare_features(pd.DataFrame([passenger]))
    probability = float(model.predict_proba(row)[0, 1])
    return int(probability >= threshold), probability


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

