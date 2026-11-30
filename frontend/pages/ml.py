import streamlit as st

from backend.services.ml import load_titanic, load_genderclass_baseline, compare_models, summarize


@st.cache_data(show_spinner="Loading Titanic data...")
def _load_data():
    return load_titanic()


def render() -> None:
    st.title("Machine Learning · Titanic")
    st.caption("Exploratory analysis and stratified 5-fold comparison of classification models.")

    try:
        data = _load_data()
    except Exception as exc:
        st.error(f"Could not load the Titanic training data: {exc}")
        st.caption("Check the internet connection or place train.csv in the data/ folder.")
        return

    overview, missing = st.tabs(["Dataset overview", "Model comparison"])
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


