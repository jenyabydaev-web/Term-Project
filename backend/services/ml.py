from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier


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
    x_train, x_valid, y_train, y_valid = train_test_split(
        features, target, test_size=0.2, random_state=42, stratify=target
    )
    candidates = {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }
    rows = []
    for name, estimator in candidates.items():
        model = make_pipeline(preprocess, estimator)
        model.fit(x_train, y_train)
        prediction = model.predict(x_valid)
        probability = model.predict_proba(x_valid)[:, 1]
        rows.append({
            "Model": name,
            "Recall": recall_score(y_valid, prediction, zero_division=0),
            "Precision": precision_score(y_valid, prediction, zero_division=0),
            "F1": f1_score(y_valid, prediction, zero_division=0),
            "AUROC": roc_auc_score(y_valid, probability),
            "PR-AUC": average_precision_score(y_valid, probability),
        })
    return pd.DataFrame(rows).round(4).sort_values("F1", ascending=False).reset_index(drop=True)
