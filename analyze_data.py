import pandas as pd
import numpy as np

print("Loading data...")
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print(f"Train shape: {train.shape}")
print(f"Test shape: {test.shape}")

# Find missing columns
train_cols = set(train.columns)
test_cols = set(test.columns)
print(f"Columns only in train: {train_cols - test_cols}")
print(f"Columns only in test: {test_cols - train_cols}")

# Check basic stats of numerical columns to see shift
features = [c for c in train.columns if c not in ['id', 'Label']]
shift_scores = []
for f in features:
    train_mean = train[f].replace([np.inf, -np.inf], np.nan).dropna().mean()
    test_mean = test[f].replace([np.inf, -np.inf], np.nan).dropna().mean()
    
    train_std = train[f].replace([np.inf, -np.inf], np.nan).dropna().std()
    
    if train_std > 0:
        shift = abs(train_mean - test_mean) / train_std
        shift_scores.append((f, shift))

shift_scores.sort(key=lambda x: x[1], reverse=True)
print("\nTop 10 Feature Shifts (Difference in Means / Train Std):")
for f, s in shift_scores[:10]:
    print(f"{f}: {s:.4f}")

