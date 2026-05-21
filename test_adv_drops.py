import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.ensemble import HistGradientBoostingClassifier, ExtraTreesClassifier
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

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

print("\n--- Identifying Drifting Features (Adversarial) ---")
X_adv = pd.concat([X, X_test], ignore_index=True)
y_adv = np.concatenate([np.zeros(len(X)), np.ones(len(X_test))])

adv_model = lgb.LGBMClassifier(n_estimators=150, max_depth=5, random_state=42, verbose=-1)
adv_model.fit(X_adv, y_adv)

importances = adv_model.feature_importances_
feature_imp = pd.DataFrame({'feature': X.columns, 'imp': importances}).sort_values('imp', ascending=False)
ranked_drifting_features = feature_imp['feature'].tolist()

# Reverting to the shallow, highly-regularized parameters that got the 0.9876 score
def get_regularized_models():
    return {
        "XGBoost": xgb.XGBClassifier(
            learning_rate=0.03, n_estimators=450, max_depth=6, 
            subsample=0.8, colsample_bytree=0.5, reg_alpha=10.0, reg_lambda=20.0, random_state=42, n_jobs=-1
        ),
        "LightGBM": lgb.LGBMClassifier(
            learning_rate=0.03, n_estimators=450, max_depth=6, num_leaves=31, 
            subsample=0.8, colsample_bytree=0.5, reg_alpha=10.0, reg_lambda=20.0, random_state=42, verbose=-1, n_jobs=-1
        ),
        "CatBoost": CatBoostClassifier(
            iterations=450, learning_rate=0.03, depth=6, l2_leaf_reg=20.0,
            random_state=42, verbose=0, thread_count=-1
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=450, max_depth=6, max_leaf_nodes=31, 
            l2_regularization=20.0, random_state=42
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=450, max_depth=10, min_samples_leaf=10, max_features=0.5,
            random_state=42, n_jobs=-1
        )
    }

drops = [3, 5, 7]

for k in drops:
    print(f"\n==========================================")
    print(f"Testing Drop Top {k} Drifting Features...")
    print(f"==========================================")
    to_drop = ranked_drifting_features[:k]
    
    X_clean = X.drop(columns=to_drop)
    X_test_clean = X_test.drop(columns=to_drop)
    
    models = get_regularized_models()
    test_probs = []
    
    for name, model in models.items():
        print(f"Training {name}...")
        if name in ["XGBoost", "ExtraTrees"]:
            model.fit(X_clean, y, sample_weight=weights)
        else:
            model.fit(X_clean, y)
        test_probs.append(model.predict_proba(X_test_clean))
        
    ensemble_probs = sum(test_probs) / len(test_probs)
    final_preds = np.argmax(ensemble_probs, axis=1)
    final_preds_decoded = le.inverse_transform(final_preds)
    
    filename = f'submission_adv_drop_{k}.csv'
    sub = pd.DataFrame({'id': test_id, 'Label': final_preds_decoded})
    sub.to_csv(filename, index=False)
    print(f"Saved {filename}")
