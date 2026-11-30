import streamlit as st

from backend.services.ml import load_titanic, load_genderclass_baseline, compare_models, summarize, tune_xgboost
from backend.services.babynames import load_babynames, name_timeline


@st.cache_data(show_spinner="Loading Titanic data...")
def _load_data():
    return load_titanic()


@st.cache_data(show_spinner="Loading baby-name data...")
def _load_babynames(year: int):
    return load_babynames(year)


@st.cache_data(show_spinner="Loading historical name snapshots...")
def _name_timeline(name: str, sex: str):
    return name_timeline(name, sex)


def render() -> None:
    st.title("Machine Learning · Titanic")
    st.caption("Exploratory analysis and stratified 5-fold comparison of classification models.")

    try:
        data = _load_data()
    except Exception as exc:
        st.error(f"Could not load the Titanic training data: {exc}")
        st.caption("Check the internet connection or place train.csv in the data/ folder.")
        return

    overview, baby_names_tab, missing = st.tabs(["Titanic overview", "Baby names EDA", "Model comparison"])
    with overview:
        left, right = st.columns(2)
        left.metric("Rows", f"{len(data):,}")
        right.metric("Columns", len(data.columns))
        st.dataframe(summarize(data), use_container_width=True, hide_index=True)
        st.subheader("Survival by passenger class")
        chart_data = data.groupby("Pclass", as_index=False)["Survived"].mean()
        st.bar_chart(chart_data, x="Pclass", y="Survived")
        st.subheader("Sample rows")
        st.dataframe(data.head(10), use_container_width=True, hide_index=True)

        try:
            baseline = load_genderclass_baseline()
            survived_share = baseline["Survived"].mean() * 100
            st.subheader("Provided Titanic test baseline")
            st.caption("genderclassmodel.csv contains 418 baseline predictions for test.csv; it is not the test set's ground truth.")
            st.metric("Baseline predictions marked survived", f"{survived_share:.1f}%")
        except FileNotFoundError:
            pass

    with baby_names_tab:
        st.subheader("US baby names across time")
        st.caption("Second EDA dataset from Chapter 13 of Python for Data Analysis. Source files contain name, sex, and births for each year.")
        year = st.slider("Snapshot year", min_value=1880, max_value=2010, value=2010)
        try:
            names = _load_babynames(year)
            female_births = int(names.loc[names["Sex"].eq("F"), "Births"].sum())
            total_births = int(names["Births"].sum())
            col1, col2, col3 = st.columns(3)
            col1.metric("Name records", f"{len(names):,}")
            col2.metric("Births represented", f"{total_births:,}")
            col3.metric("Female share", f"{female_births / total_births:.1%}" if total_births else "—")

            st.subheader(f"Most common names in {year}")
            top_names = names.nlargest(15, "Births").sort_values("Births")
            st.bar_chart(top_names, x="Name", y="Births", color="Sex")
            st.dataframe(names.sort_values("Births", ascending=False).head(15), use_container_width=True, hide_index=True)

            st.subheader("Historical trend for one name")
            trend_col, sex_col = st.columns([2, 1])
            chosen_name = trend_col.text_input("Name", value="Mary")
            chosen_sex = sex_col.selectbox("Dataset sex category", ["F", "M"])
            if st.button("Show name trend"):
                trend = _name_timeline(chosen_name, chosen_sex)
                st.line_chart(trend, x="Year", y="Births")
        except Exception as exc:
            st.error(f"Could not load the baby-name data: {exc}")
            st.caption("The selected annual data file is read from the public book repository.")

    with missing:
        st.write("Metrics are averaged across five stratified folds. Preprocessing is fitted separately inside each fold.")
        if st.button("Run 5-fold model comparison", type="primary"):
            with st.spinner("Training and comparing models..."):
                try:
                    results = compare_models(data)
                    st.dataframe(results, use_container_width=True, hide_index=True)
                    if not results.empty:
                        best = results.sort_values("F1", ascending=False).iloc[0]
                        st.success(f"Best baseline by F1: {best['Model']} (F1 = {best['F1']:.3f})")
                except Exception as exc:
                    st.error(f"Model comparison failed: {exc}")
        if st.button("Tune XGBoost with 5-fold search"):
            with st.spinner("Searching 12 XGBoost configurations across five folds..."):
                try:
                    tuned_result, best_params = tune_xgboost(data)
                    st.subheader("Tuned XGBoost result")
                    st.dataframe(tuned_result, use_container_width=True, hide_index=True)
                    st.json(best_params)
                except Exception as exc:
                    st.error(f"XGBoost tuning failed: {exc}")


