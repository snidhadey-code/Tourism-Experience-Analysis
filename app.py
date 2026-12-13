import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
from pathlib import Path

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Tourism Experience Analysis",
    page_icon="🌍",
    layout="wide"
)

BASE = Path(__file__).resolve().parent

# CUSTOM DESIGN
st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
    color: #172b4d;
}
[data-testid="stSidebar"] {
    background-color: #e4edf7;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #dce4ef;
}
h1, h2, h3 {
    color: #123c69 !important;
}
</style>
""", unsafe_allow_html=True)


# LOAD DATA AND MODELS
@st.cache_data
def load_data():
    return pd.read_csv(
        BASE / "data" / "cleaned_tourism.csv"
    )


@st.cache_resource
def load_model(filename):
    return joblib.load(BASE / "models" / filename)


df = load_data()

rating_model = load_model("rating_model.pkl")
visit_model = load_model("visit_mode_model.pkl")
rec_model = load_model("recommendation_model.pkl")


# SIDEBAR
st.sidebar.title("🌍 Tourism Analytics")
st.sidebar.caption("Tourism Experience Analysis")

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Tourist Behaviour",
        "Attraction Analysis",
        "Rating Prediction",
        "Visit Mode Prediction",
        "Recommendations",
        "Model Performance",
        "Dataset Explorer"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Global Filters")

years = sorted(df["VisitYear"].dropna().unique())

selected_years = st.sidebar.multiselect(
    "Visit Year",
    years,
    default=years
)

continents = sorted(
    df["Continent"].dropna().unique()
)

selected_continents = st.sidebar.multiselect(
    "Continent",
    continents,
    default=continents
)

modes = sorted(df["VisitMode"].dropna().unique())

selected_modes = st.sidebar.multiselect(
    "Visit Mode",
    modes,
    default=modes
)

filtered = df[
    df["VisitYear"].isin(selected_years)
    & df["Continent"].isin(selected_continents)
    & df["VisitMode"].isin(selected_modes)
].copy()

st.sidebar.divider()
st.sidebar.caption("Developed by Snigdha Dey")


# CHART FUNCTION
def show_chart(fig):
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=20, r=20, t=60, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)


def count_chart(data, column, title, top=15):
    counts = (
        data[column]
        .value_counts()
        .head(top)
        .rename_axis(column)
        .reset_index(name="Visits")
    )

    fig = px.bar(
        counts,
        x=column,
        y="Visits",
        color="Visits",
        color_continuous_scale="Teal",
        title=title
    )
    show_chart(fig)


# EXECUTIVE OVERVIEW
if page == "Executive Overview":

    st.title("🌍 Tourism Experience Analysis")
    st.markdown(
        "Interactive tourism intelligence and "
        "machine learning dashboard"
    )

    if filtered.empty:
        st.warning("No records match your filters.")
        st.stop()

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric(
        "Total Visits",
        f"{len(filtered):,}"
    )

    c2.metric(
        "Unique Tourists",
        f"{filtered['UserId'].nunique():,}"
    )

    c3.metric(
        "Average Rating",
        f"{filtered['Rating'].mean():.2f}/5"
    )

    c4.metric(
        "Attractions",
        filtered["AttractionId"].nunique()
    )

    c5.metric(
        "Countries",
        filtered["Country"].nunique()
    )

    st.divider()

    yearly = (
        filtered.groupby("VisitYear")
        .size()
        .reset_index(name="Visits")
    )

    left, right = st.columns(2)

    with left:
        show_chart(px.line(
            yearly,
            x="VisitYear",
            y="Visits",
            markers=True,
            title="Annual Tourism Trends"
        ))

    with right:
        show_chart(px.pie(
            filtered,
            names="VisitMode",
            hole=0.5,
            title="Visit Mode Distribution"
        ))

    left, right = st.columns(2)

    with left:
        count_chart(
            filtered,
            "Attraction",
            "Top 10 Most Visited Attractions",
            10
        )

    with right:
        count_chart(
            filtered,
            "Continent",
            "Tourist Origins by Continent"
        )

    st.subheader("Key Insights")

    st.success(
        f"The selected dataset contains "
        f"{len(filtered):,} visits with an average "
        f"rating of {filtered['Rating'].mean():.2f}."
    )


# TOURIST BEHAVIOUR
elif page == "Tourist Behaviour":

    st.title("👥 Tourist Behaviour Analysis")

    if filtered.empty:
        st.warning("No records match your filters.")
        st.stop()

    left, right = st.columns(2)

    with left:
        count_chart(
            filtered,
            "Country",
            "Top Tourist Origin Countries",
            10
        )

    with right:
        count_chart(
            filtered,
            "Region",
            "Tourist Distribution by Region"
        )

    monthly = (
        filtered.groupby("VisitMonth")
        .size()
        .reset_index(name="Visits")
        .sort_values("VisitMonth")
    )

    show_chart(px.line(
        monthly,
        x="VisitMonth",
        y="Visits",
        markers=True,
        title="Monthly Tourism Seasonality"
    ))

    left, right = st.columns(2)

    with left:
        show_chart(px.box(
            filtered,
            x="VisitMode",
            y="Rating",
            color="VisitMode",
            title="Ratings by Visit Mode"
        ))

    with right:
        show_chart(px.pie(
            filtered,
            names="VisitMode",
            title="Travel Preferences",
            hole=0.4
        ))

    heatmap = pd.crosstab(
        filtered["Continent"],
        filtered["VisitMode"]
    )

    show_chart(px.imshow(
        heatmap,
        text_auto=True,
        color_continuous_scale="Blues",
        aspect="auto",
        title="Continent vs Visit Mode"
    ))


# ATTRACTION ANALYSIS
elif page == "Attraction Analysis":

    st.title("🏝️ Attraction Analysis")

    if filtered.empty:
        st.warning("No records match your filters.")
        st.stop()

    summary = (
        filtered.groupby(
            ["Attraction", "AttractionType"]
        )
        .agg(
            Visits=("Rating", "size"),
            AverageRating=("Rating", "mean")
        )
        .reset_index()
    )

    left, right = st.columns(2)

    with left:
        count_chart(
            filtered,
            "AttractionType",
            "Popular Attraction Categories"
        )

    with right:
        top = summary.nlargest(10, "AverageRating")

        show_chart(px.bar(
            top,
            x="AverageRating",
            y="Attraction",
            orientation="h",
            color="AverageRating",
            title="Highest Rated Attractions"
        ))

    show_chart(px.scatter(
        summary,
        x="Visits",
        y="AverageRating",
        size="Visits",
        color="AttractionType",
        hover_name="Attraction",
        title="Popularity vs Tourist Satisfaction"
    ))

    st.subheader("Attraction Performance Table")

    st.dataframe(
        summary.sort_values(
            "Visits", ascending=False
        ).round(2),
        use_container_width=True,
        hide_index=True
    )


# MODEL INPUT FUNCTION
def prediction_inputs(model, prefix):

    features = list(model.feature_names_in_)
    values = {}

    source = df.copy()

    geographic = ["Continent", "Region", "Country"]

    for feature in geographic:

        if feature in features:

            options = sorted(
                source[feature].dropna().unique()
            )

            if not options:
                st.warning("No valid geographic options.")
                st.stop()

            values[feature] = st.selectbox(
                feature,
                options,
                key=f"{prefix}_{feature}"
            )

            source = source[
                source[feature] == values[feature]
            ]

    if "Attraction" in features:

        attractions = sorted(
            df["Attraction"].dropna().unique()
        )

        values["Attraction"] = st.selectbox(
            "Select Attraction",
            attractions,
            key=f"{prefix}_attraction"
        )

    for feature in features:

        if feature in values:
            continue

        if feature == "AttractionType":

            options = df.loc[
                df["Attraction"] == values["Attraction"],
                "AttractionType"
            ].dropna().unique()

            values[feature] = st.selectbox(
                "Attraction Type",
                sorted(options),
                key=f"{prefix}_type"
            )

        elif feature == "VisitYear":

            values[feature] = st.selectbox(
                "Visit Year",
                sorted(df["VisitYear"].unique()),
                key=f"{prefix}_year"
            )

        elif feature == "VisitMonth":

            values[feature] = st.selectbox(
                "Visit Month",
                list(range(1, 13)),
                key=f"{prefix}_month"
            )

        else:

            values[feature] = st.selectbox(
                feature,
                sorted(df[feature].dropna().unique()),
                key=f"{prefix}_{feature}"
            )

    return pd.DataFrame(
        [values],
        columns=features
    )


# RATING PREDICTION
if page == "Rating Prediction":

    st.title("⭐ Attraction Rating Prediction")

    st.info(
        "Estimate tourist satisfaction using the "
        "trained regression model."
    )

    inputs = prediction_inputs(
        rating_model, "rating"
    )

    if st.button("Predict Rating", type="primary"):

        prediction = float(
            rating_model.predict(inputs)[0]
        )

        prediction = np.clip(prediction, 1, 5)

        st.metric(
            "Predicted Rating",
            f"{prediction:.2f}/5"
        )

        st.progress(float(prediction / 5))

        st.caption(
            "This is an estimated rating, not a "
            "guaranteed outcome."
        )

    st.warning(
        "The regression model has limited predictive "
        "strength. Test R² is approximately 0.104."
    )


# VISIT MODE PREDICTION
elif page == "Visit Mode Prediction":

    st.title("🧳 Visit Mode Prediction")

    st.info(
        "Predict the likely travel mode of a tourist "
        "using the trained classification model."
    )

    inputs = prediction_inputs(
        visit_model, "visit"
    )

    if st.button("Predict Visit Mode", type="primary"):

        prediction = visit_model.predict(inputs)[0]

        st.success(
            f"Predicted Visit Mode: {prediction}"
        )

        if hasattr(visit_model, "predict_proba"):

            probabilities = visit_model.predict_proba(
                inputs
            )[0]

            results = pd.DataFrame({
                "Visit Mode": [
                    str(x) for x in visit_model.classes_
                ],
                "Probability": probabilities
            })

            show_chart(px.bar(
                results,
                x="Visit Mode",
                y="Probability",
                color="Probability",
                title="Prediction Probabilities"
            ))

    st.warning(
        "The classification model achieved approximately "
        "36% test accuracy. Predictions should be "
        "treated as exploratory estimates."
    )


# RECOMMENDATION SYSTEM
elif page == "Recommendations":

    st.title("🎯 Personalized Recommendations")

    st.markdown(
        "Discover attractions based on tourist "
        "preferences and historical ratings."
    )

    user_type = st.radio(
        "Select User Type",
        ["Existing User", "New User"],
        horizontal=True
    )

    matrix = rec_model["matrix"]
    similarity = rec_model["similarity"]

    attractions = (
        df.groupby(
            ["AttractionId", "Attraction", "AttractionType"]
        )
        .agg(
            AverageRating=("Rating", "mean"),
            Visits=("Rating", "size")
        )
        .reset_index()
    )

    global_mean = df["Rating"].mean()
    minimum_votes = 50

    attractions["PopularityScore"] = (
        attractions["Visits"]
        * attractions["AverageRating"]
        + minimum_votes * global_mean
    ) / (
        attractions["Visits"] + minimum_votes
    )

    number = st.slider(
        "Number of Recommendations",
        3, 10, 5
    )

    user_id = None

    if user_type == "Existing User":

        user_id = st.selectbox(
            "Select User ID",
            sorted(df["UserId"].unique())
        )

    if st.button(
        "Generate Recommendations",
        type="primary"
    ):

        result = attractions.copy()
        personalized = False

        if user_id is not None:

            history = df[df["UserId"] == user_id]

            visited = history["AttractionId"].unique()

            result = result[
                ~result["AttractionId"].isin(visited)
            ].copy()

            # Item-based collaborative filtering
            if (
                isinstance(matrix, pd.DataFrame)
                and user_id in matrix.index
                and isinstance(similarity, pd.DataFrame)
                and set(matrix.columns).issubset(
                    similarity.index
                )
                and set(matrix.columns).issubset(
                    similarity.columns
                )
            ):

                ratings = matrix.loc[user_id]
                rated = ratings[ratings > 0].dropna()

                scores = {}

                for item in result["AttractionId"]:

                    if item in similarity.index:

                        common = rated.index.intersection(
                            similarity.columns
                        )

                        weights = similarity.loc[
                            item, common
                        ]

                        denominator = weights.abs().sum()

                        if denominator > 0:

                            scores[item] = float(
                                (
                                    weights * rated[common]
                                ).sum() / denominator
                            )

                if scores:

                    result["Score"] = (
                        result["AttractionId"]
                        .map(scores)
                        .fillna(result["PopularityScore"])
                    )

                    personalized = True

            if not personalized:

                preferred = (
                    history.groupby("AttractionType")
                    ["Rating"].mean()
                )

                result["Score"] = (
                    0.7 * result["PopularityScore"]
                    + 0.3 * result["AttractionType"]
                    .map(preferred)
                    .fillna(global_mean)
                )

        else:

            result["Score"] = result["PopularityScore"]

        result = result.nlargest(number, "Score")

        if personalized:
            st.success("Collaborative recommendations")
        elif user_id is not None:
            st.info("Preference-based recommendations")
        else:
            st.info("Popularity-based recommendations")

        if result.empty:
            st.warning("No unvisited attractions available.")

        for _, row in result.iterrows():

            with st.container(border=True):

                st.subheader(row["Attraction"])

                a, b, c = st.columns(3)

                a.metric(
                    "Average Rating",
                    f"{row['AverageRating']:.2f}"
                )

                b.metric(
                    "Total Visits",
                    f"{row['Visits']:,}"
                )

                c.metric(
                    "Recommendation Score",
                    f"{row['Score']:.2f}"
                )

                st.caption(
                    f"Category: {row['AttractionType']}"
                )


# MODEL PERFORMANCE
elif page == "Model Performance":

    st.title("📊 Machine Learning Performance")

    tab1, tab2, tab3 = st.tabs([
        "Regression",
        "Classification",
        "Recommendation"
    ])

    with tab1:

        st.subheader("Rating Prediction")

        a, b, c = st.columns(3)

        a.metric("MAE", "0.712")
        b.metric("RMSE", "0.9031")
        c.metric("R²", "0.104")

        st.caption(
            "Best model: Random Forest. "
            "The model explains approximately 10.4% "
            "of test-set rating variation."
        )

        for filename in [
            "regression_results.csv",
            "regression_test_results.csv"
        ]:

            path = BASE / "models" / filename

            if path.exists():

                st.dataframe(
                    pd.read_csv(path),
                    use_container_width=True
                )

    with tab2:

        st.subheader("Visit Mode Classification")

        a, b = st.columns(2)

        a.metric("Test Accuracy", "36%")
        b.metric("Weighted F1 Score", "0.38")

        path = (
            BASE / "models"
            / "classification_test_results.csv"
        )

        if path.exists():

            st.dataframe(
                pd.read_csv(path),
                use_container_width=True
            )

        path = (
            BASE / "models" / "confusion_matrix.csv"
        )

        if path.exists():

            cm = pd.read_csv(path, index_col=0)

            numeric = cm.apply(
                pd.to_numeric, errors="coerce"
            )

            show_chart(px.imshow(
                numeric,
                text_auto=True,
                color_continuous_scale="Blues",
                title="Classification Confusion Matrix",
                labels=dict(
                    x="Predicted",
                    y="Actual",
                    color="Count"
                )
            ))

    with tab3:

        st.subheader("Recommendation System")

        st.write(
            "The application uses collaborative filtering "
            "when the saved model structure is compatible, "
            "with preference-based and popularity-based "
            "fallbacks."
        )

        st.info(
            "Recommendation accuracy has not yet "
            "been independently evaluated."
        )


# DATASET EXPLORER
elif page == "Dataset Explorer":

    st.title("📁 Dataset Explorer")

    a, b, c = st.columns(3)

    a.metric("Records", f"{len(filtered):,}")
    b.metric("Columns", len(filtered.columns))
    c.metric(
        "Duplicate Rows",
        int(filtered.duplicated().sum())
    )

    search = st.text_input("Search Attraction")

    display = filtered.copy()

    if search:

        display = display[
            display["Attraction"].astype(str)
            .str.contains(
                search,
                case=False,
                na=False,
                regex=False
            )
        ]

    st.dataframe(
        display,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Filtered Dataset",
        display.to_csv(index=False).encode("utf-8"),
        file_name="filtered_tourism.csv",
        mime="text/csv"
    )


# FOOTER
st.divider()

st.caption(
    "Tourism Experience Analysis | "
    "Data Analytics & Machine Learning | "
    "Developed by Snigdha Dey"
)