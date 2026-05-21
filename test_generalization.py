import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import KBinsDiscretizer
from sklearn.linear_model import LogisticRegression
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
        df = df.drop(['SHIELD_DestinationPort'], axis=1)

    if 'Cap_Total_Fwd_Packets' in df.columns and 'Nat_Total_Backward_Packets' in df.columns:
        tot_pkts = df['Cap_Total_Fwd_Packets'] + df['Nat_Total_Backward_Packets']
        df['Fwd_Pkt_Ratio'] = df['Cap_Total_Fwd_Packets'] / (tot_pkts + 1e-9)

    return df

print("Loading data...")
train = pd.read_csv('train.csv')
train = preprocess(train)
y_raw = train['Label']
X = train.drop(['id', 'Label'], axis=1, errors='ignore')

# 1. Simulate noisy test data (Gaussian noise)
random_noise = np.random.normal(0, X.std() * 0.1, X.shape)
X_noisy = X + random_noise

# Clip outliers
lower_bounds = X.quantile(0.01)
upper_bounds = X.quantile(0.99)
X = X.clip(lower=lower_bounds, upper=upper_bounds, axis=1)
X_noisy = X_noisy.clip(lower=lower_bounds, upper=upper_bounds, axis=1)

# Apply Discretization (Binning)
print("Applying KBinsDiscretizer...")
binner = KBinsDiscretizer(n_bins=15, encode='ordinal', strategy='quantile')
X_binned = pd.DataFrame(binner.fit_transform(X), columns=X.columns, index=X.index)
X_noisy_binned = pd.DataFrame(binner.transform(X_noisy), columns=X.columns, index=X.index)

le = LabelEncoder()
y = le.fit_transform(y_raw)
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# --- Enhanced Hyperparameters for Base Models ---
def get_base_models():
    return [
        ('xgb', xgb.XGBClassifier(
            learning_rate=0.01, n_estimators=600, max_depth=7, 
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
        )),
        ('lgb', lgb.LGBMClassifier(
            learning_rate=0.01, n_estimators=600, max_depth=7, num_leaves=63, 
            subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=-1
        )),
        ('cat', CatBoostClassifier(
            iterations=600, learning_rate=0.01, depth=7, 
            random_state=42, verbose=0, thread_count=-1
        )),
        ('hg', HistGradientBoostingClassifier(
            learning_rate=0.01, max_iter=600, max_depth=7, 
            max_leaf_nodes=63, random_state=42
        )),
        ('et', ExtraTreesClassifier(
            n_estimators=600, max_depth=15, 
            random_state=42, n_jobs=-1
        ))
    ]

# --- 1. Stacking ---
def run_stacking(X_train, y_train, X_test):
    base_models = get_base_models()
    meta_X_train = np.zeros((X_train.shape[0], len(base_models) * len(np.unique(y_train))))
    meta_X_test = np.zeros((X_test.shape[0], len(base_models) * len(np.unique(y_train))))
    
    skf_inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    for i, (name, model) in enumerate(base_models):
        test_preds = np.zeros((X_test.shape[0], len(np.unique(y_train))))
        for tr_idx, va_idx in skf_inner.split(X_train, y_train):
            model.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            meta_X_train[va_idx, i*len(np.unique(y_train)):(i+1)*len(np.unique(y_train))] = model.predict_proba(X_train.iloc[va_idx])
            test_preds += model.predict_proba(X_test) / skf_inner.n_splits
        meta_X_test[:, i*len(np.unique(y_train)):(i+1)*len(np.unique(y_train))] = test_preds
        
    meta_model = LogisticRegression(max_iter=1000)
    meta_model.fit(meta_X_train, y_train)
    return meta_model.predict(meta_X_test)

# --- 2. Pseudo Labeling ---
def run_pseudo_labeling(X_train, y_train, X_test):
    model = lgb.LGBMClassifier(learning_rate=0.01, n_estimators=600, max_depth=7, num_leaves=63, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=-1)
    model.fit(X_train, y_train)
    probs = model.predict_proba(X_test)
    max_probs = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    
    confident_idx = np.where(max_probs > 0.95)[0]
    if len(confident_idx) > 0:
        X_train_pseudo = pd.concat([X_train, X_test.iloc[confident_idx]])
        y_train_pseudo = np.concatenate([y_train, preds[confident_idx]])
        model.fit(X_train_pseudo, y_train_pseudo)
        
    return model.predict(X_test)

# --- 3. Adversarial Validation ---
def run_adversarial(X_train, y_train, X_test):
    X_train_adv = pd.concat([X_train, X_test])
    y_train_adv = np.array([0]*len(X_train) + [1]*len(X_test))
    
    adv_model = lgb.LGBMClassifier(learning_rate=0.05, n_estimators=100, random_state=42, verbose=-1, n_jobs=-1)
    adv_model.fit(X_train_adv, y_train_adv)
    
    importances = pd.Series(adv_model.feature_importances_, index=X_train.columns)
    to_drop = importances.nlargest(3).index.tolist()
    
    X_train_dropped = X_train.drop(columns=to_drop)
    X_test_dropped = X_test.drop(columns=to_drop)
    
    model = lgb.LGBMClassifier(learning_rate=0.01, n_estimators=600, max_depth=7, num_leaves=63, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=-1)
    model.fit(X_train_dropped, y_train)
    return model.predict(X_test_dropped)


methods = {
    "Adversarial": run_adversarial,
    "Pseudo Labeling": run_pseudo_labeling,
    "Stacking": run_stacking
}

print("\n--- Testing Advanced Meta-Strategies under Distribution Shift ---")
for method_name, method_func in methods.items():
    for use_binned in [False, True]:
        binned_str = "WITH Binning" if use_binned else "WITHOUT Binning"
        print(f"\nEvaluating: {method_name} - {binned_str}...")
        
        current_X = X_binned if use_binned else X
        current_X_noisy = X_noisy_binned if use_binned else X_noisy

        # Only running 1 fold to save time for this extensive test since the models are heavy
        for fold, (train_idx, val_idx) in enumerate(skf.split(current_X, y)):
            if fold > 0: break
            
            X_tr, y_tr = current_X.iloc[train_idx], y[train_idx]
            X_va_clean, y_va = current_X.iloc[val_idx], y[val_idx]
            X_va_noisy = current_X_noisy.iloc[val_idx]
            
            clean_preds = method_func(X_tr, y_tr, X_va_clean)
            noisy_preds = method_func(X_tr, y_tr, X_va_noisy)
            
            clean_f1 = f1_score(y_va, clean_preds, average='macro')
            noisy_f1 = f1_score(y_va, noisy_preds, average='macro')
            drop = clean_f1 - noisy_f1
            
            print(f"  Clean F1: {clean_f1:.4f}  |  Noisy F1: {noisy_f1:.4f}  |  Drop: -{drop:.4f}")
