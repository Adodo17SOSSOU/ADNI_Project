import pandas as pd
from sklearn.model_selection import train_test_split

# Load your all_metadata.csv
meta = pd.read_csv("metadata/all_metadata.csv")

# Filter to keep only CN and AD
meta = meta[meta['Research Group'].isin(['CN', 'AD'])]

# Stratified train-test split
train_df, test_df = train_test_split(
    meta,
    test_size=0.2,
    stratify=meta['Research Group'],
    random_state=42
)

# Save clean splits
train_df.to_csv("metadata/train.csv", index=False)
test_df.to_csv("metadata/test.csv", index=False)

print("Train size:", len(train_df))
print("Test size:", len(test_df))
print("Train distribution:\n", train_df['Research Group'].value_counts())
print("Test distribution:\n", test_df['Research Group'].value_counts())

