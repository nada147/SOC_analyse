import pandas as pd

path = "SOC/raw_data/GUIDE_Test.parquet"

df = pd.read_parquet(path)

df = df.drop(columns=["Usage"])

df.to_parquet(path, index=False)

print("Colonne Usage supprimée.")
print(df.columns.tolist())