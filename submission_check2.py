import pandas as pd
import numpy as np

best = pd.read_csv('submission_adversarial.csv') 
balanced = pd.read_csv('submission_balanced.csv')

print(f"Agreement between Best and Balanced: {(best['Label'] == balanced['Label']).mean():.4f}")

# Show difference in distributions
print("\nBest Distribution:")
print(best['Label'].value_counts(normalize=True))

print("\nBalanced Distribution:")
print(balanced['Label'].value_counts(normalize=True))
