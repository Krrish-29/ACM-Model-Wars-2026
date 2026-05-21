import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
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

print("Preprocessing...")
train = preprocess(train)
test = preprocess(test)

y_raw = train['Label']
X = train.drop(['id', 'Label'], axis=1, errors='ignore')

test_id = test['id'] if 'id' in test.columns else None
X_test = test.drop(['id'], axis=1, errors='ignore')

print("Clipping heavy tails to combat distribution shift...")
# For tree models like ExtraTrees, clipping is very helpful.
lower_bounds = X.quantile(0.01)
upper_bounds = X.quantile(0.99)
X = X.clip(lower=lower_bounds, upper=upper_bounds, axis=1)
X_test = X_test.clip(lower=lower_bounds, upper=upper_bounds, axis=1)

# Impute NaN so Extra Trees doesn't crash (Boosting handles NaNs natively, ET does not always)
X = X.fillna(-999)
X_test = X_test.fillna(-999)

le = LabelEncoder()
y = le.fit_transform(y_raw)

weights = compute_sample_weight(class_weight='balanced', y=y)

X_train, X_val, y_train, y_val, w_train, w_val = train_test_split(
    X, y, weights, test_size=0.2, stratify=y, random_state=42
)

def get_models():
    return {
        "": xgb.XGBClassifier(
            learning_rate=0.03, n_estimators=450, max_depth=6, 
            subsample=0.8, colsample_bytree=0.5, 
            reg_alpha=10.0, reg_lambda=20.0, 
            random_state=42, eval_metric='mlogloss'
        ),
        "LightGBM": lgb.LGBMClassifier(
            learning_rate=0.03, n_estimators=450, max_depth=6, num_leaves=31,
            subsample=0.8, colsample_bytree=0.5,
            reg_alpha=10.0, reg_lambda=20.0,
            class_weight='balanced', random_state=42, verbose=-1, min_child_samples=50
        ),
        "CatBoost": CatBoostClassifier(
            iterations=450, learning_rate=0.03, depth=6,
            l2_leaf_reg=20.0, random_strength=10.0,
            auto_class_weights='Balanced', random_state=42, verbose=0, colsample_bylevel=0.5
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=450, max_leaf_nodes=31,
            l2_regularization=20.0, random_state=42
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300, max_depth=12, class_weight='balanced',
            max_features=0.5, n_jobs=-1, random_state=42
        )
    }

print("\n--- Local Validation on 20% Data ---")
val_models = get_models()
val_probs = []

for name, model in val_models.items():
    print(f"Training {name} on 80% split...")
    if name == "XGBoost":
        model.fit(X_train, y_train, sample_weight=w_train)
    elif name == "ExtraTrees":
        model.fit(X_train, y_train, sample_weight=w_train)
    else:
        model.fit(X_train, y_train)
    val_probs.append(model.predict_proba(X_val))

ensemble_val_probs = sum(val_probs) / len(val_probs)
val_preds = np.argmax(ensemble_val_probs, axis=1)
score = f1_score(y_val, val_preds, average='macro')
print(f"-> Ensemble Macro F1 Score on Validation Set: {score:.5f}\n")

print("--- Final Training on ALL Data ---")
final_models = get_models()
test_probs = []

for name, model in final_models.items():
    print(f"Training {name} on ALL data...")
    if name == "XGBoost":
        model.fit(X, y, sample_weight=weights)
    elif name == "ExtraTrees":
        model.fit(X, y, sample_weight=weights)
    else:
        model.fit(X, y)
    test_probs.append(model.predict_proba(X_test))

print("Ensembling final predictions (5 Models)...")
# taking a simple average of all 5
ensemble_test_probs = sum(test_probs) / len(test_probs)
final_preds = np.argmax(ensemble_test_probs, axis=1)

final_preds_decoded = le.inverse_transform(final_preds)

print("Saving submission...")
sub = pd.DataFrame({'id': test_id, 'Label': final_preds_decoded})
sub.to_csv('submission_ensemble_v4.csv', index=False)
print("Done! Submission saved as submission_ensemble_v4.csv")
