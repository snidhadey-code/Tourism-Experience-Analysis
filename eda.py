import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE = Path(__file__).resolve().parent

df = pd.read_csv(BASE / "data/cleaned_tourism.csv")

output = BASE / "visualizations"
output.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

def save_chart(title, filename, xlabel="", ylabel=""):
    plt.title(title, fontsize=15, fontweight="bold")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(output / filename, dpi=200)
    plt.close()

# 1. Rating distribution
plt.figure(figsize=(9, 5))
sns.countplot(data=df, x="Rating", color="steelblue")
save_chart("Tourist Rating Distribution",
           "01_rating_distribution.png",
           "Rating", "Visits")

# 2. Visit mode distribution
plt.figure(figsize=(10, 5))
df["VisitMode"].value_counts().plot(
    kind="bar", color="teal")
plt.xticks(rotation=30)
save_chart("Visit Mode Distribution",
           "02_visit_modes.png", "Mode", "Visits")

# 3. Top 10 attractions
plt.figure(figsize=(12, 7))
df["Attraction"].value_counts().head(10).sort_values().plot(
    kind="barh", color="royalblue")
save_chart("Top 10 Tourist Attractions",
           "03_top_attractions.png", "Visits", "Attraction")

# 4. Yearly tourism trend
plt.figure(figsize=(10, 5))
df.groupby("VisitYear").size().plot(
    marker="o", color="darkorange")
save_chart("Yearly Tourism Trends",
           "04_yearly_trend.png", "Year", "Visits")

# 5. Monthly tourism trend
plt.figure(figsize=(10, 5))
df.groupby("VisitMonth").size().reindex(
    range(1, 13), fill_value=0).plot(
    marker="o", color="purple")
plt.xticks(range(1, 13))
save_chart("Monthly Tourism Trends",
           "05_monthly_trend.png", "Month", "Visits")

# 6. Visits by user continent
plt.figure(figsize=(10, 5))
df["Continent"].value_counts().plot(
    kind="bar", color="seagreen")
plt.xticks(rotation=30)
save_chart("Visits by User Continent",
           "06_continent.png", "Continent", "Visits")

# 7. Top 10 user countries
plt.figure(figsize=(11, 6))
df["Country"].value_counts().head(10).sort_values().plot(
    kind="barh", color="coral")
save_chart("Top 10 Tourist Origin Countries",
           "07_countries.png", "Visits", "Country")

# 8. Attraction type popularity
plt.figure(figsize=(12, 7))
df["AttractionType"].value_counts().sort_values().plot(
    kind="barh", color="mediumseagreen")
save_chart("Attraction Type Popularity",
           "08_attraction_types.png", "Visits", "Type")

# 9. Average rating by visit mode
plt.figure(figsize=(10, 5))
df.groupby("VisitMode")["Rating"].mean().sort_values().plot(
    kind="barh", color="slateblue")
save_chart("Average Rating by Visit Mode",
           "09_mode_rating.png", "Average Rating", "Mode")

# 10. Average rating by attraction type
plt.figure(figsize=(12, 7))
df.groupby("AttractionType")["Rating"].mean().sort_values().plot(
    kind="barh", color="darkcyan")
save_chart("Average Rating by Attraction Type",
           "10_type_rating.png", "Average Rating", "Type")

# 11. Visit mode and attraction type heatmap
plt.figure(figsize=(12, 9))
pivot = pd.crosstab(df["AttractionType"], df["VisitMode"])
sns.heatmap(pivot, annot=True, fmt="d", cmap="YlGnBu")
save_chart("Attraction Preferences by Visit Mode",
           "11_preference_heatmap.png")

# 12. Rating distribution by visit mode
plt.figure(figsize=(11, 6))
sns.boxplot(data=df, x="VisitMode", y="Rating")
plt.xticks(rotation=30)
save_chart("Rating Distribution by Visit Mode",
           "12_rating_boxplot.png", "Visit Mode", "Rating")

print("=" * 50)
print("EDA COMPLETED SUCCESSFULLY")
print("Total transactions:", len(df))
print("Unique users:", df["UserId"].nunique())
print("Average rating:", round(df["Rating"].mean(), 2))
print("12 visualizations generated")
print("Saved in:", output)
print("=" * 50)