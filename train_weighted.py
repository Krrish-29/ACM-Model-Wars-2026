import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, f1_score
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

print("Loading data...")
train = pd.read_csv('train.csv')

# Handle infinite values
train = train.replace([np.inf, -np.inf], np.nan)
train = train.fillna(-999)

y_raw = train['Label']
X = train.drop(['id', 'Label'], axis=1, errors='ignore')

# We don't need to LabelEncode if XGB/LGBM handles integers, but since we are missing label 0:
le = LabelEncoder()
y = le.fit_transform(y_raw)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(y))

print(f"Target classes: {le.classes_}")

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, y_tr = X.iloc[train_idx], y[train_idx]
    X_va, y_va = X.iloc[val_idx], y[val_idx]
    
    # Using class_weight='balanced'
    model = lgb.LGBMClassifier(
        learning_rate=0.03, 
        n_estimators=500, 
        max_depth=6, 
        class_weight='balanced',
        random_state=42, 
        verbose=-1, 
        n_jobs=-1
    )
    
    model.fit(X_tr, y_tr)
    preds = model.predict(X_va)
    oof_preds[val_idx] = preds
    
    print(f"Fold {fold+1} Macro F1: {f1_score(y_va, preds, average='macro'):.5f}")

print("\nOut of Fold Classification Report:")
print(classification_report(y, oof_preds, target_names=[str(c) for c in le.classes_]))
