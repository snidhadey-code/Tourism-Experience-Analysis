import pandas as pd
from pathlib import Path

data_folder = Path(__file__).resolve().parent / "data"

files = sorted(data_folder.glob("*.xlsx"))

for file in files:
    df = pd.read_excel(file)

    print("\n" + "=" * 60)
    print("DATASET:", file.name)
    print("=" * 60)

    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Rows:", df.duplicated().sum())

    print("\nFirst 3 Rows:")
    print(df.head(3).to_string(index=False))

print("\nAll datasets inspected successfully!")