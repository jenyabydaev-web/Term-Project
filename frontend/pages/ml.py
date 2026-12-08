import altair as alt
import pandas as pd
import streamlit as st

from backend.services.ml import (
    compare_feature_ablation,
    compare_models,
    compare_test_predictions_to_baseline,
    cross_validated_diagnostics,
    evaluate_oof_threshold,
    nested_model_selection_cv,
    fit_best_predictor,
    load_genderclass_baseline,
    load_titanic,
    model_feature_importance,
    predict_survival,
    summarize,
    tune_xgboost,
)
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


@st.cache_resource(show_spinner="Selecting the best 5-fold model and fitting it on Titanic training data...")
def _best_predictor():
    return fit_best_predictor(_load_data())


@st.cache_data(show_spinner=False)
def _cached_model_comparison(data: pd.DataFrame) -> pd.DataFrame:
    return compare_models(data)


@st.cache_data(show_spinner=False)
def _cached_diagnostics(data: pd.DataFrame, model_name: str):
    return cross_validated_diagnostics(data, model_name)


@st.cache_data(show_spinner=False)
def _cached_feature_ablation(data: pd.DataFrame, model_name: str) -> pd.DataFrame:
    return compare_feature_ablation(data, model_name)


@st.cache_data(show_spinner=False)
def _cached_nested_selection(data: pd.DataFrame) -> pd.DataFrame:
    return nested_model_selection_cv(data)


def render() -> None:
    st.title("Machine Learning · Titanic")
    st.caption("Exploratory analysis and stratified 5-fold comparison of classification models.")

    try:
        data = _load_data()
    except Exception as exc:
        st.error(f"Could not load the Titanic training data: {exc}")
        st.caption("Check the internet connection or place train.csv in the data/ folder.")
        return

    overview, baby_names_tab, missing, prediction_tab = st.tabs(
        ["Titanic overview", "Baby names EDA", "Model comparison", "Survival prediction"]
    )
    with overview:
        survival_share = float(data["Survived"].mean())
        cabin_missing = float(data["Cabin"].isna().mean()) if "Cabin" in data else 0.0
        median_age = float(data["Age"].median()) if "Age" in data else 0.0
        with st.container(border=True):
            st.markdown("### Titanic training snapshot")
            snapshot_cols = st.columns(4)
            snapshot_cols[0].metric("Passengers", f"{len(data):,}")
            snapshot_cols[1].metric("Survived", f"{survival_share:.1%}")
            snapshot_cols[2].metric("Median age", f"{median_age:.0f}")
            snapshot_cols[3].metric("No cabin recorded", f"{cabin_missing:.1%}")
        with st.expander("Inspect dataset columns and sample rows"):
            st.dataframe(summarize(data), width="stretch", hide_index=True)
            st.dataframe(data.head(10), width="stretch", hide_index=True)
        eda_left, eda_right = st.columns(2)
        survival_by_class = (
            data.groupby(["Pclass", "Sex"], as_index=False)["Survived"]
            .mean()
            .rename(columns={"Survived": "Survival rate"})
        )
        eda_left.subheader("Survival rate by class and sex")
        eda_left.bar_chart(
            survival_by_class,
            x="Pclass",
            y="Survival rate",
            color="Sex",
            stack=False,
        )

        age_data = data.dropna(subset=["Age"]).copy()
        age_data["Age group"] = pd.cut(
            age_data["Age"],
            bins=[0, 12, 18, 30, 45, 60, 80],
            labels=["0–12", "13–18", "19–30", "31–45", "46–60", "61–80"],
            include_lowest=True,
        )
        survival_by_age = (
            age_data.groupby(["Age group", "Sex"], observed=False, as_index=False)["Survived"]
            .mean()
            .rename(columns={"Survived": "Survival rate"})
            .dropna(subset=["Survival rate"])
        )
        survival_by_age["Age group"] = survival_by_age["Age group"].astype(str)
        eda_right.subheader("Survival rate by age and sex")
        eda_right.bar_chart(
            survival_by_age,
            x="Age group",
            y="Survival rate",
            color="Sex",
            stack=False,
        )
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
            st.bar_chart(
                top_names,
                x="Births",
                y="Name",
                color="Sex",
                horizontal=True,
                stack=False,
            )
            st.dataframe(names.sort_values("Births", ascending=False).head(15), width="stretch", hide_index=True)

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
        st.write(
            "Compare models with stratified 5-fold validation. Every passenger's diagnostic "
            "prediction is made by a model that did not train on that passenger."
        )
        if st.button("Run 5-fold model comparison", type="primary"):
            with st.spinner("Training ten candidates across five stratified folds..."):
                try:
                    st.session_state["titanic_model_results"] = _cached_model_comparison(data)
                    st.session_state.pop("titanic_model_comparison_error", None)
                except Exception as exc:
                    st.session_state["titanic_model_comparison_error"] = str(exc)

        comparison_error = st.session_state.get("titanic_model_comparison_error")
        if comparison_error:
            st.error(f"Model comparison failed: {comparison_error}")

        results = st.session_state.get("titanic_model_results")
        if results is not None and not results.empty:
            best = results.iloc[0]
            with st.container(border=True):
                st.markdown("### Cross-validation leaders")
                leader_cols = st.columns(4)
                leader_cols[0].metric("Best by mean F1", str(best["Model"]))
                leader_cols[1].metric("Mean F1", f"{best['F1']:.3f}")
                leader_cols[2].metric("Mean ROC-AUC", f"{best['AUROC']:.3f}")
                leader_cols[3].metric("F1 fold variability", f"±{best['F1 SD']:.3f}")

            with st.expander("View full model score table"):
                st.dataframe(results, width="stretch", hide_index=True)

            st.subheader("Compare model scores")
            st.caption(
                "Higher is better for F1, ROC-AUC, and PR-AUC. Fold variability is "
                "reported separately in the table."
            )
            chart_data = results[["Model", "F1", "AUROC", "PR-AUC"]].melt(
                id_vars="Model", var_name="Metric", value_name="Score"
            )
            st.bar_chart(
                chart_data,
                x="Model",
                y="Score",
                color="Metric",
                horizontal=True,
                stack=False,
                height=420,
            )

            with st.expander("Feature ablation · do the added groups help?"):
                st.caption(
                    "The classifier and five stratified folds stay fixed. The base keeps the original "
                    "passenger fields and Title; each row adds one engineered group or all groups."
                )
                st.markdown(
                    "- Family: FamilySize, IsAlone, FamilyGroup\n"
                    "- Cabin: HasCabin, CabinDeck\n"
                    "- Fare: FarePerPerson"
                )
                ablation_model = st.selectbox(
                    "Keep this classifier fixed",
                    options=results["Model"].tolist(),
                    index=0,
                    key="titanic_ablation_model",
                )
                if st.button("Compare feature groups", key="run_feature_ablation"):
                    with st.spinner(f"Comparing feature groups with {ablation_model} across five folds..."):
                        try:
                            st.session_state["titanic_feature_ablation"] = _cached_feature_ablation(
                                data, ablation_model
                            )
                            st.session_state["titanic_feature_ablation_model"] = ablation_model
                            st.session_state.pop("titanic_feature_ablation_error", None)
                        except Exception as exc:
                            st.session_state["titanic_feature_ablation_error"] = str(exc)
                if st.session_state.get("titanic_feature_ablation_error"):
                    st.error(f"Feature ablation failed: {st.session_state['titanic_feature_ablation_error']}")
                ablation = st.session_state.get("titanic_feature_ablation")
                if (
                    ablation is not None
                    and st.session_state.get("titanic_feature_ablation_model") == ablation_model
                ):
                    st.bar_chart(
                        ablation,
                        x="Feature set",
                        y="Mean F1",
                        horizontal=True,
                        height=300,
                        sort=False,
                    )
                    st.dataframe(ablation, width="stretch", hide_index=True)
                    st.caption("F1 change is an absolute difference from the base model; 0.01 equals one percentage point.")

            with st.expander("Nested validation · estimate the model-selection procedure"):
                st.caption(
                    "Five outer folds are kept untouched while each fold selects one of the ten candidate "
                    "models using three inner folds. The outer scores estimate the complete selection process. "
                    "The separate XGBoost hyperparameter search is not included in this nested run."
                )
                if st.button("Run nested 5×3 validation", key="run_nested_model_selection"):
                    with st.spinner("Selecting models inside 15 inner-fold rounds and scoring five outer folds..."):
                        try:
                            st.session_state["titanic_nested_cv"] = _cached_nested_selection(data)
                            st.session_state.pop("titanic_nested_cv_error", None)
                        except Exception as exc:
                            st.session_state["titanic_nested_cv_error"] = str(exc)
                if st.session_state.get("titanic_nested_cv_error"):
                    st.error(f"Nested validation failed: {st.session_state['titanic_nested_cv_error']}")
                nested = st.session_state.get("titanic_nested_cv")
                if nested is not None and not nested.empty:
                    metric_cols = st.columns(4)
                    for column, metric, label in zip(
                        metric_cols,
                        ("Outer F1", "Outer ROC-AUC", "Outer PR-AUC", "Outer Brier score"),
                        ("Outer F1 · mean ± SD", "Outer ROC-AUC", "Outer PR-AUC", "Outer Brier · lower is better"),
                    ):
                        column.metric(
                            label,
                            f"{nested[metric].mean():.3f} ± {nested[metric].std(ddof=1):.3f}"
                            if metric == "Outer F1"
                            else f"{nested[metric].mean():.3f}",
                        )
                    st.bar_chart(
                        nested,
                        x="Outer fold",
                        y="Outer F1",
                        height=260,
                        sort=False,
                    )
                    selected_counts = (
                        nested["Selected model"].value_counts()
                        .rename_axis("Model selected inside outer training data")
                        .reset_index(name="Outer folds selected")
                    )
                    st.dataframe(selected_counts, width="stretch", hide_index=True)
                    with st.expander("Inspect each outer fold"):
                        st.dataframe(nested, width="stretch", hide_index=True)

            selected_model = st.selectbox(
                "Model for detailed diagnostics",
                options=results["Model"].tolist(),
                index=0,
            )
            threshold = st.slider(
                "Decision threshold for the confusion matrix",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
                help="Lower thresholds predict more survivors; higher thresholds are more conservative.",
            )
            with st.spinner(f"Building out-of-fold diagnostics for {selected_model}..."):
                try:
                    out_of_fold, roc_data, pr_data, calibration_data, diagnostics = (
                        _cached_diagnostics(data, selected_model)
                    )
                    confusion, threshold_metrics = evaluate_oof_threshold(out_of_fold, threshold)
                except Exception as exc:
                    st.error(f"Could not build model diagnostics: {exc}")
                else:
                    st.subheader(f"Diagnostics · {selected_model}")
                    score_cols = st.columns(6)
                    score_cols[0].metric("OOF ROC-AUC", f"{diagnostics['OOF ROC-AUC']:.3f}")
                    score_cols[1].metric("OOF PR-AUC", f"{diagnostics['OOF PR-AUC']:.3f}")
                    score_cols[2].metric("OOF Brier · lower is better", f"{diagnostics['OOF Brier score']:.3f}")
                    score_cols[3].metric(f"F1 at {threshold:.2f}", f"{threshold_metrics['F1']:.3f}")
                    score_cols[4].metric("Precision", f"{threshold_metrics['Precision']:.3f}")
                    score_cols[5].metric("Recall", f"{threshold_metrics['Recall']:.3f}")

                    confusion_long = (
                        confusion.rename_axis("Actual")
                        .reset_index()
                        .melt(id_vars="Actual", var_name="Predicted", value_name="Count")
                    )
                    matrix = alt.Chart(confusion_long).mark_rect().encode(
                        x=alt.X("Predicted:N", title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Actual:N", title=None),
                        color=alt.Color("Count:Q", title="Passengers", scale=alt.Scale(scheme="blues")),
                        tooltip=["Actual:N", "Predicted:N", "Count:Q"],
                    )
                    matrix_labels = alt.Chart(confusion_long).mark_text(
                        fontSize=18, fontWeight="bold", color="#F3F6FC"
                    ).encode(
                        x=alt.X("Predicted:N"),
                        y=alt.Y("Actual:N"),
                        text=alt.Text("Count:Q"),
                    )
                    st.subheader("Confusion matrix")
                    st.altair_chart((matrix + matrix_labels).properties(height=210), width="stretch")

                    roc_col, pr_col = st.columns(2)
                    roc_col.subheader("ROC curve")
                    roc_col.line_chart(
                        roc_data,
                        x="False positive rate",
                        y=["True positive rate", "Random baseline"],
                        height=300,
                    )
                    pr_col.subheader("Precision-recall curve")
                    pr_col.line_chart(
                        pr_data,
                        x="Recall",
                        y=["Precision", "No-skill baseline"],
                        height=300,
                    )
                    st.subheader("Probability calibration")
                    st.caption(
                        "A calibrated model's observed survival rate follows the diagonal reference line."
                    )
                    st.line_chart(
                        calibration_data,
                        x="Mean predicted probability",
                        y=["Observed survival rate", "Ideal calibration"],
                        height=300,
                    )
                    with st.expander("How to interpret the threshold and Brier score"):
                        st.write(
                            "The threshold changes the predicted class, not the estimated probability. "
                            "Brier score measures probability error; lower values are better. "
                            "These are out-of-fold estimates on the training dataset, not test-set accuracy."
                        )

        st.subheader("Tune XGBoost")
        st.caption("Searches a compact set of tree, regularization, and class-imbalance settings.")
        if st.button("Tune XGBoost with 5-fold search"):
            with st.spinner("Searching 12 XGBoost configurations across five folds..."):
                try:
                    tuned_result, best_params = tune_xgboost(data)
                    st.session_state["titanic_tuned_result"] = tuned_result
                    st.session_state["titanic_tuned_params"] = best_params
                    st.session_state.pop("titanic_tuning_error", None)
                except Exception as exc:
                    st.session_state["titanic_tuning_error"] = str(exc)
        if st.session_state.get("titanic_tuning_error"):
            st.error(f"XGBoost tuning failed: {st.session_state['titanic_tuning_error']}")
        if st.session_state.get("titanic_tuned_result") is not None:
            with st.container(border=True):
                st.markdown("#### Tuned XGBoost result")
                st.dataframe(
                    st.session_state["titanic_tuned_result"],
                    width="stretch",
                    hide_index=True,
                )
                st.json(st.session_state["titanic_tuned_params"])

        st.subheader("Compare selected model with the provided test baseline")
        st.caption(
            "genderclassmodel.csv contains baseline predictions, not hidden true labels. "
            "This reports prediction agreement, not test accuracy."
        )
        if st.button("Compare predictions on test.csv"):
            with st.spinner("Fitting the selected model and comparing 418 test predictions..."):
                try:
                    summary, comparison = compare_test_predictions_to_baseline(data)
                    model_name = summary.pop("Selected model")
                    st.success(f"Selected model by mean F1: {model_name}")
                    cols = st.columns(4)
                    cols[0].metric("Model", model_name)
                    cols[1].metric("Rows compared", summary["Rows compared"])
                    cols[2].metric("Agreement with baseline", f"{summary['Agreement with baseline']:.1%}")
                    cols[3].metric(
                        "Model / baseline survival share",
                        f"{summary['Selected model survival share']:.1%} / "
                        f"{summary['Baseline survival share']:.1%}",
                    )
                    st.dataframe(comparison.head(20), width="stretch", hide_index=True)
                except Exception as exc:
                    st.error(f"Could not compare test predictions: {exc}")

    with prediction_tab:
        st.subheader("Titanic passenger survival prediction")
        st.caption("The selected model is chosen by mean F1 across stratified 5-fold validation, then fitted on train.csv.")
        with st.form("titanic_prediction_form"):
            left, right = st.columns(2)
            pclass = left.selectbox("Ticket class (Pclass)", [1, 2, 3], index=2)
            sex = left.radio("Sex", ["male", "female"], horizontal=True)
            age = left.slider("Age", 0, 80, 29)
            sibsp = left.slider("Siblings / spouses aboard (SibSp)", 0, 8, 0)
            parch = left.slider("Parents / children aboard (Parch)", 0, 6, 0)
            fare = right.number_input("Fare", min_value=0.0, max_value=600.0, value=15.0, step=1.0)
            embarked = right.radio("Embarked", ["S", "C", "Q"], horizontal=True)
            title = right.selectbox("Title", ["Mr", "Mrs", "Miss", "Master", "Rare"])
            cabin_deck = right.selectbox(
                "Cabin deck (if known)",
                ["Unknown", "A", "B", "C", "D", "E", "F", "G", "T"],
            )
            decision_threshold = left.slider(
                "Decision threshold",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
                help="The model still reports its probability; this threshold controls the displayed class.",
            )
            predict = st.form_submit_button("Predict survival", type="primary")

        if predict:
            passenger = {
                "Pclass": pclass,
                "Sex": sex,
                "Age": age,
                "SibSp": sibsp,
                "Parch": parch,
                "Fare": fare,
                "Embarked": embarked,
                "Title": title,
                "CabinDeck": cabin_deck,
            }
            try:
                with st.spinner("Loading the selected model and calculating the prediction..."):
                    selected_name, model = _best_predictor()
                    survived, probability = predict_survival(
                        model, passenger, threshold=decision_threshold
                    )
                st.success(f"Prediction complete with {selected_name}.")
                result_col, probability_col, threshold_col = st.columns(3)
                result_col.metric("Prediction", "Survived" if survived else "Did not survive")
                probability_col.metric("Survival probability", f"{probability:.1%}")
                threshold_col.metric("Decision threshold", f"{decision_threshold:.0%}")
                st.progress(
                    probability,
                    text=f"Estimated survival probability: {probability:.1%}",
                )
                importance = model_feature_importance(model)
                if not importance.empty:
                    st.subheader("Features used most by the selected model")
                    st.caption(
                        "Global feature importance for this fitted model; it does not explain "
                        "the individual passenger's prediction or imply causation."
                    )
                    st.bar_chart(
                        importance,
                        x="Importance",
                        y="Feature",
                        horizontal=True,
                        height=380,
                    )
            except Exception as exc:
                st.error(f"Could not predict survival: {exc}")

