from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "babynames"
RAW_URL = "https://raw.githubusercontent.com/wesm/pydata-book/3rd-edition/datasets/babynames/yob{year}.txt"
TIMELINE_YEARS = (1880, 1900, 1950, 2000, 2010)


def load_babynames(year: int) -> pd.DataFrame:
    """Load one annual US baby-name file from the book's public data repository."""
    local = DATA_DIR / f"yob{year}.txt"
    source = local if local.exists() else RAW_URL.format(year=year)
    data = pd.read_csv(source, names=["Name", "Sex", "Births"])
    data["Year"] = year
    return data


def name_timeline(name: str, sex: str) -> pd.DataFrame:
    """Return counts for a selected name in five historical snapshots."""
    rows = []
    normalized_name = name.strip().casefold()
    if not normalized_name:
        return pd.DataFrame(columns=["Year", "Births"])

    for year in TIMELINE_YEARS:
        data = load_babynames(year)
        match = data.loc[
            data["Name"].str.casefold().eq(normalized_name) & data["Sex"].eq(sex),
            "Births",
        ]
        rows.append({"Year": year, "Births": int(match.sum())})
    return pd.DataFrame(rows)

