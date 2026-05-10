import pandas as pd
from sklearn.model_selection import train_test_split
import os

# Load dataset
df = pd.read_csv("data/raw/reviews.csv")

# Remove null values
df.dropna(inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

# Keep only needed columns
df = df[['review', 'label']]

# Train-test split
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42
)

# Create processed directory
os.makedirs("data/processed", exist_ok=True)

# Save processed files
train_df.to_csv("data/processed/train.csv", index=False)
test_df.to_csv("data/processed/test.csv", index=False)

print("Preprocessing completed successfully.")