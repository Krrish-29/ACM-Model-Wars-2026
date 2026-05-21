import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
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
test = pd.read_csv('test.csv')

train = preprocess(train)
test = preprocess(test)

y_raw = train['Label']
X = train.drop(['id', 'Label'], axis=1, errors='ignore')
test_ids = test['id']
X_test = test.drop(['id'], axis=1, errors='ignore')

le = LabelEncoder()
y = le.fit_transform(y_raw)

# Drop top 5 drifting features (as found previously via adversarial validation)
# Let's quickly find the top 5 adversarial drifting features
X_train_adv = pd.concat([X, X_test])
y_train_adv = np.array([0]*len(X) + [1]*len(X_test))

print("Running Adversarial Validation to drop drifted features...")
adv_model = lgb.LGBMClassifier(learning_rate=0.05, n_estimators=100, random_state=42, verbose=-1, n_jobs=-1)
adv_model.fit(X_train_adv, y_train_adv)

importances = pd.Series(adv_model.feature_importances_, index=X.columns)
to_drop = importances.nlargest(5).index.tolist()
print(f"Dropping top 5 drifting features: {to_drop}")

X = X.drop(columns=to_drop)
X_test = X_test.drop(columns=to_drop)

# Train the Main Model with Class Weights
print("Training Balanced LGBM Model...")
model = lgb.LGBMClassifier(
    learning_rate=0.01, 
    n_estimators=1200, 
    max_depth=6, 
    num_leaves=63,
    class_weight='balanced', # Key addition!
    subsample=0.8, 
    colsample_bytree=0.8, 
    reg_alpha=10.0, # High regularization
    random_state=42, 
    verbose=-1, 
    n_jobs=-1
)

model.fit(X, y)
print("Predicting on Test set...")
preds = model.predict(X_test)

# Inverse transform to original labels
final_preds = le.inverse_transform(preds)

submission = pd.DataFrame({'id': test_ids, 'Label': final_preds})
submission.to_csv('submission_balanced.csv', index=False)
print("Saved `submission_balanced.csv`!")
