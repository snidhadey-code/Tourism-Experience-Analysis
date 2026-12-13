import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(__file__).resolve().parent

df = pd.read_csv(
    BASE / "data/cleaned_tourism.csv"
)

models_dir = BASE / "models"
models_dir.mkdir(exist_ok=True)

# User-attraction rating matrix
matrix = df.pivot_table(
    index="UserId",
    columns="AttractionId",
    values="Rating",
    aggfunc="mean"
)

# Item-item collaborative filtering
similarity = cosine_similarity(
    matrix.fillna(0).T
)

similarity_df = pd.DataFrame(
    similarity,
    index=matrix.columns,
    columns=matrix.columns
)

# Attraction information
attractions = df.groupby(
    "AttractionId"
).agg(
    Attraction=("Attraction", "first"),
    AttractionType=("AttractionType", "first"),
    AverageRating=("Rating", "mean"),
    TotalVisits=("Rating", "count")
)

# Weighted popularity score
global_mean = df["Rating"].mean()
m = attractions["TotalVisits"].median()

v = attractions["TotalVisits"]
r = attractions["AverageRating"]

attractions["PopularityScore"] = (
    (v * r + m * global_mean) / (v + m)
)

def recommend(user_id, top_n=5):

    candidates = attractions.copy()

    # New user: popularity-based recommendations
    if user_id not in matrix.index:
        return candidates.sort_values(
            "PopularityScore",
            ascending=False
        ).head(top_n)

    user_ratings = matrix.loc[user_id].dropna()

    visited = user_ratings.index

    candidates = candidates.drop(
        index=visited,
        errors="ignore"
    )

    scores = {}

    for attraction_id in candidates.index:

        similarities = similarity_df.loc[
            attraction_id, visited
        ]

        denominator = similarities.abs().sum()

        if denominator > 0:
            score = np.dot(
                similarities,
                user_ratings
            ) / denominator
        else:
            score = candidates.loc[
                attraction_id,
                "PopularityScore"
            ]

        scores[attraction_id] = score

    candidates["PredictedRating"] = pd.Series(
        scores, dtype=float
    )

    candidates["RecommendationScore"] = (
        0.8 * candidates["PredictedRating"]
        + 0.2 * candidates["PopularityScore"]
    )

    return candidates.sort_values(
        "RecommendationScore",
        ascending=False
    ).head(top_n)

# Save recommendation system assets
joblib.dump(
    {
        "matrix": matrix,
        "similarity": similarity_df,
        "attractions": attractions
    },
    models_dir / "recommendation_model.pkl"
)

attractions.to_csv(
    models_dir / "attraction_rankings.csv"
)

# Test recommendation system
sample_user = matrix.index[0]

print("=" * 50)
print("RECOMMENDATION SYSTEM COMPLETED")
print("=" * 50)

print("Total users:", len(matrix))
print("Total attractions:", len(attractions))

print("\nSample User:", sample_user)

print("\nPersonalized Recommendations:")
print(recommend(sample_user).to_string())

print("\nNew User Recommendations:")
print(recommend(-1).to_string())

print("\nRecommendation model saved successfully!")