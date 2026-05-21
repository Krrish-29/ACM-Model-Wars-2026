import pandas as pd
import numpy as np

print("Loading predictions...")
adv = pd.read_csv('submission_adversarial.csv')   # Peak Score: 0.9876
pseudo = pd.read_csv('submission_adv_pseudo.csv') # Strong Variant: 0.9838
stack = pd.read_csv('submission_adv_stacking.csv') # Stacking: ~0.9829

# Combine into a single dataframe
blend_df = pd.DataFrame({
    'adv': adv['Label'],
    'pseudo': pseudo['Label'],
    'stack': stack['Label']
})

print("\nVoting Process Started...")
# Plurality Vote: Calculate the mode across the 3 models for each row
final_labels = blend_df.mode(axis=1)[0].astype(int)

# The mode function can return floats if there is a tie, so ensure we cast it securely
sub = adv.copy()
sub['Label'] = final_labels

sub.to_csv('submission_ultimate_blend.csv', index=False)
print("Saved final ensembled submission as `submission_ultimate_blend.csv`!")

# Let's see how many labels were actually completely overturned by the blend
overturned = (sub['Label'] != adv['Label']).sum()
print(f"\nThe blend successfully overturned {overturned} predictions from the base Adversarial model.")
