import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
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
    return [
        ("XGB", xgb.XGBClassifier(
            learning_rate=0.01, n_estimators=600, max_depth=7, 
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
        )),
        ("LGBM", lgb.LGBMClassifier(
            learning_rate=0.01, n_estimators=600, max_depth=7, num_leaves=63, 
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=-1
        )),
        ("CatB", CatBoostClassifier(
            iterations=600, learning_rate=0.01, depth=7, 
            random_state=42, verbose=0, thread_count=-1
        )),
        ("Hist", HistGradientBoostingClassifier(
            learning_rate=0.01, max_iter=600, max_depth=7, 
            max_leaf_nodes=63, random_state=42
        )),
        ("ET", ExtraTreesClassifier(
            n_estimators=600, max_depth=15, 
            random_state=42, n_jobs=-1
        ))
    ]

# Setup OOF Matrices for Stacking
# 5 models * 7 classes = 35 meta features
num_classes = len(np.unique(y))
meta_X = np.zeros((X.shape[0], 5 * num_classes))
meta_X_test = np.zeros((X_test.shape[0], 5 * num_classes))

print("Generating Out-Of-Fold Predictions for Stacking...")
# We use 3 splits to save time for this execution
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    print(f"\n--- Fold {fold+1} ---")
    X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_va = y[train_idx], y[val_idx]
    w_tr = weights[train_idx]
    
    models = get_models()
    for col_idx, (name, model) in enumerate(models):
        print(f"  Training {name}...")
        if name in ["XGB", "ET"]:
            model.fit(X_tr, y_tr, sample_weight=w_tr)
        else:
            model.fit(X_tr, y_tr)
            
        val_probs = model.predict_proba(X_va)
        meta_X[val_idx, col_idx*num_classes : (col_idx+1)*num_classes] = val_probs
        
        # Add to test predictions matrix
        meta_X_test[:, col_idx*num_classes : (col_idx+1)*num_classes] += model.predict_proba(X_test) / skf.n_splits

print("\n--- Training Meta-Model (Logistic Regression) ---")
meta_model = LogisticRegression(max_iter=1000, random_state=42)
meta_model.fit(meta_X, y)

print("Predicting with Meta-Model...")
final_preds = meta_model.predict(meta_X_test)

final_preds_decoded = le.inverse_transform(final_preds)
sub = pd.DataFrame({'id': test_id, 'Label': final_preds_decoded})
sub.to_csv('submission_stacking.csv', index=False)
print("Done! Submission saved as submission_stacking.csv")