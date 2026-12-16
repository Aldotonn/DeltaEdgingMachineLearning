import pandas as pd
df = pd.read_parquet("option_dataset.parquet.gzip")
print(df.shape); print(df.dtypes); print(df.head())