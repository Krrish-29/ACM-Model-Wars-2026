import pandas as pd
import numpy as np

# Load the submissions to check agreement
best = pd.read_csv('submission_adversarial.csv') 
pseudo = pd.read_csv('submission_adv_pseudo.csv')
stack = pd.read_csv('submission_adv_stacking.csv')

print(f"Agreement between Adversarial (Best) and Pseudo: {(best['Label'] == pseudo['Label']).mean():.4f}")
print(f"Agreement between Best and Stacking: {(best['Label'] == stack['Label']).mean():.4f}")
print(f"Agreement between Pseudo and Stacking: {(pseudo['Label'] == stack['Label']).mean():.4f}")
