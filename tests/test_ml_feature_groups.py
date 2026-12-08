import pandas as pd
import pytest

from backend.services.ml import _prepare_features


def _sample_data() -> pd.DataFrame:
    return pd.DataFrame({
        "PassengerId": [1, 2],
        "Survived": [1, 0],
        "Pclass": [1, 3],
        "Name": ["Allen, Miss. Mary", "Smith, Mr. John"],
        "Sex": ["female", "male"],
        "Age": [22.0, 35.0],
        "SibSp": [1, 0],
        "Parch": [2, 0],
        "Fare": [60.0, 10.0],
        "Cabin": ["C23 C25", None],
        "Embarked": ["S", "Q"],
        "Ticket": ["PC 123", "A 456"],
    })


def test_feature_groups_are_derived_from_source_columns_without_target():
    data = _sample_data()

    base = _prepare_features(data, feature_groups=set())
    family = _prepare_features(data, feature_groups={"family"})
    cabin = _prepare_features(data, feature_groups={"cabin"})
    fare = _prepare_features(data, feature_groups={"fare"})
    complete = _prepare_features(data)

    assert "Survived" not in complete.columns
    assert not {"FamilySize", "IsAlone", "FamilyGroup", "CabinDeck", "HasCabin", "FarePerPerson"} & set(base.columns)

    assert family["FamilySize"].tolist() == [4, 1]
    assert family["IsAlone"].tolist() == [0, 1]
    assert family["FamilyGroup"].tolist() == ["Small family", "Solo"]

    assert cabin["CabinDeck"].tolist() == ["C", "Unknown"]
    assert cabin["HasCabin"].tolist() == [1, 0]

    assert fare["FarePerPerson"].tolist() == [15.0, 10.0]
    assert {"FamilySize", "IsAlone", "FamilyGroup", "HasCabin", "CabinDeck", "FarePerPerson"} <= set(complete.columns)


def test_unknown_feature_group_is_rejected():
    with pytest.raises(ValueError, match="Unknown engineered feature groups"):
        _prepare_features(_sample_data(), feature_groups={"invented"})
