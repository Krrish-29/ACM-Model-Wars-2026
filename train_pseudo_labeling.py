import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier

def preprocess(df):
    df = df.replace([np.inf, -np.inf], np.nan)
    if 'SHIELD_DestinationPort' in df.columns:
        df['WellKnownPort'] = (df['SHIELD_DestinationPort'] <= 1023).astype(int)
        df['RegisteredPort'] = ((df['SHIELD_DestinationPort'] > 1023) & (df['SHIELD_DestinationPort'] <= 49151)).astype(int)
        df['DynamicPort'] = (df['SHIELD_DestinationPort'] > 49151).astype(int)
        common_ports = [80, 443, 22, 21, 53]
        df['IsCommonPort'] = df['SHIELD_DestinationPort'].isin(common_ports).astype(int)
        df = df.drop(['SHIELD_DestinationPort'], axis=1)

    if 'Cap_Total_Fwd_Packets' in df.columns and 'Nat_Total_Backward_Packets' in df.columns:
        tot_pkts = df['Cap_Total_Fwd_Packets'] + df['Nat_Total_Backward_Packets']
        df['Fwd_Pkt_Ratio'] = df['Cap_Total_Fwd_Packets'] / (tot_pkts + 1e-9)
        
    if 'Cap_Total_Length_of_Fwd_Packets' in df.columns and 'Nat_Total_Length_of_Bwd_Packets' in df.columns:
        tot_bytes = df['Cap_Total_Length_of_Fwd_Packets'] + df['Nat_Total_Length_of_Bwd_Packets']
        df['Fwd_Byte_Ratio'] = df['Cap_Total_Length_of_Fwd_Packets'] / (tot_bytes + 1e-9)
    return df

print("Loading data...")
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

train = preprocess(train)
test = preprocess(test)

y_raw = train['Label']
X = train.drop(['id', 'Label'], axis=1, errors='ignore')
test_id = test['id'] if 'id' in test.columns else None
X_test = test.drop(['id'], axis=1, errors='ignore')

lower_bounds = X.quantile(0.01)
upper_bounds = X.quantile(0.99)
X = X.clip(lower=lower_bounds, upper=upper_bounds, axis=1)
X_test = X_test.clip(lower=lower_bounds, upper=upper_bounds, axis=1)

X = X.fillna(-999)
X_test = X_test.fillna(-999)

le = LabelEncoder()
y = le.fit_transform(y_raw)
weights = compute_sample_weight(class_weight='balanced', y=y)

def get_models():
    return {
        "XGBoost": xgb.XGBClassifier(
            learning_rate=0.01, n_estimators=600, max_depth=7, 
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
        ),
        "LightGBM": lgb.LGBMClassifier(
            learning_rate=0.01, n_estimators=600, max_depth=7, num_leaves=63, 
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=-1
        ),
        "CatBoost": CatBoostClassifier(
            iterations=600, learning_rate=0.01, depth=7, 
            random_state=42, verbose=0, thread_count=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.01, max_iter=600, max_depth=7, 
            max_leaf_nodes=63, random_state=42
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=600, max_depth=15, 
            random_state=42, n_jobs=-1
        )
    }

print("STAGE 1: Training initial models for Pseudo-Labeling...")
initial_models = get_models()
test_probs = []

for name, model in initial_models.items():
    print(f"Training {name}...")
    if name in ["XGBoost", "ExtraTrees"]:
        model.fit(X, y, sample_weight=weights)
    else:
        model.fit(X, y)
    test_probs.append(model.predict_proba(X_test))

ensemble_probs = sum(test_probs) / len(test_probs)

# Pseudo-labeling logic
max_probs = np.max(ensemble_probs, axis=1)
confident_preds = np.argmax(ensemble_probs, axis=1)

# Extract test rows where ensemble is > 99% confident
confidence_threshold = 0.99
confident_mask = max_probs > confidence_threshold
print(f"Found {confident_mask.sum()} highly confident test predictions. Merging into train set...")

pseudo_X = X_test[confident_mask]
pseudo_y = confident_preds[confident_mask]

# Combine Train and Pseudo-Labeled Test Data
X_augmented = pd.concat([X, pseudo_X], ignore_index=True)
y_augmented = np.concatenate([y, pseudo_y])
aug_weights = compute_sample_weight(class_weight='balanced', y=y_augmented)

print("\nSTAGE 2: Retraining final models on Augmented Data...")
final_models = get_models()
final_test_probs = []

for name, model in final_models.items():
    print(f"Retraining {name} on {X_augmented.shape[0]} rows...")
    if name in ["XGBoost", "ExtraTrees"]:
        model.fit(X_augmented, y_augmented, sample_weight=aug_weights)
    else:
        model.fit(X_augmented, y_augmented)
    final_test_probs.append(model.predict_proba(X_test))

print("Ensembling final predictions...")
final_ensemble_probs = sum(final_test_probs) / len(final_test_probs)
final_preds = np.argmax(final_ensemble_probs, axis=1)

final_preds_decoded = le.inverse_transform(final_preds)

sub = pd.DataFrame({'id': test_id, 'Label': final_preds_decoded})
sub.to_csv('submission_pseudo.csv', index=False)
print("Done! Submission saved as submission_pseudo.csv")