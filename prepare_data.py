import pandas as pd
import sqlite3
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"

# Load all nine datasets
tables = {}

for file in sorted(DATA.glob("*.xlsx")):
    df = pd.read_excel(file)
    df.columns = df.columns.str.strip()
    df = df.drop_duplicates()

    for col in df.select_dtypes(include=["object", "string"]):
        df[col] = df[col].str.strip()
        df[col] = df[col].replace("-", pd.NA)

    tables[file.stem.lower()] = df
    print(f"Loaded {file.name}: {len(df)} rows")

city = tables["city"]
continent = tables["continent"]
country = tables["country"]
item = tables["item"]
mode = tables["mode"]
region = tables["region"]
transaction = tables["transaction"]
atype = tables["type"]
user = tables["user"]

# Handle missing city information
city["CityName"] = city["CityName"].fillna("Unknown")
user["CityId"] = user["CityId"].fillna(0).astype(int)

# Rename visit mode ID for merging
transaction = transaction.rename(
    columns={"VisitMode": "VisitModeId"}
)

# Merge transaction and user information
df = transaction.merge(
    user, on="UserId", how="left",
    validate="many_to_one"
)

# Merge attraction information
df = df.merge(
    item, on="AttractionId", how="left",
    validate="many_to_one"
)

# Merge attraction type
df = df.merge(
    atype, on="AttractionTypeId", how="left",
    validate="many_to_one"
)

# Merge visit mode
df = df.merge(
    mode, on="VisitModeId", how="left",
    validate="many_to_one"
)

# Merge visitor city
df = df.merge(
    city[["CityId", "CityName"]],
    on="CityId", how="left",
    validate="many_to_one"
)

# Merge visitor country
df = df.merge(
    country[["CountryId", "Country"]],
    on="CountryId", how="left",
    validate="many_to_one"
)

# Merge visitor region
df = df.merge(
    region[["RegionId", "Region"]],
    on="RegionId", how="left",
    validate="many_to_one"
)

# Merge visitor continent
df = df.merge(
    continent,
    on="ContinentId", how="left",
    validate="many_to_one"
)

# Confirm merges did not multiply rows
assert len(df) == len(transaction)

# Report missing values after merging
print("\nMissing values after merging:")
print(df.isna().sum())

# Fill missing descriptive values
text_columns = [
    "CityName", "Country", "Region",
    "Continent", "Attraction",
    "AttractionType", "VisitMode",
    "AttractionAddress"
]

for col in text_columns:
    df[col] = df[col].fillna("Unknown")

# Validate rating and month
df["Rating"] = pd.to_numeric(
    df["Rating"], errors="coerce"
)

df["VisitMonth"] = pd.to_numeric(
    df["VisitMonth"], errors="coerce"
)

df = df[
    df["Rating"].between(1, 5)
    & df["VisitMonth"].between(1, 12)
].copy()

# Feature engineering
df["VisitDate"] = pd.to_datetime(
    dict(
        year=df["VisitYear"],
        month=df["VisitMonth"],
        day=1
    ),
    errors="coerce"
)

df["MonthName"] = df["VisitDate"].dt.month_name()
df["Quarter"] = df["VisitDate"].dt.quarter

# Save cleaned dataset
df.to_csv(
    DATA / "cleaned_tourism.csv",
    index=False
)

# SQL database integration
with sqlite3.connect(BASE / "tourism.db") as conn:

    for name, table in tables.items():
        table.to_sql(
            name, conn,
            if_exists="replace",
            index=False
        )

    df.to_sql(
        "tourism_cleaned", conn,
        if_exists="replace",
        index=False
    )

    result = pd.read_sql_query(
        "SELECT COUNT(*) AS total_records "
        "FROM tourism_cleaned",
        conn
    )

print("\n" + "=" * 50)
print("DATA PREPARATION COMPLETED")
print("=" * 50)

print("Original transactions:", len(transaction))
print("Cleaned records:", len(df))
print("Removed records:", len(transaction) - len(df))
print("Total columns:", len(df.columns))
print("Unique users:", df["UserId"].nunique())
print("Unique attractions:", df["AttractionId"].nunique())

print("\nSQL verification:")
print(result)

print("\nFiles created:")
print("data/cleaned_tourism.csv")
print("tourism.db")