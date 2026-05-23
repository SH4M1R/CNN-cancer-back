import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("./data/ham10000/HAM10000_metadata.csv")

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["dx"],
    random_state=42
)
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["dx"],
    random_state=42
)
print(len(train_df))
print(len(val_df))
print(len(test_df))