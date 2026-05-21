import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

def preprocess_advanced(df):
    df = df.replace([np.inf, -np.inf], np.nan)
    
    if 'SHIELD_DestinationPort' in df.columns:
        df['WellKnownPort'] = (df['SHIELD_DestinationPort'] <= 1023).astype(int)
        df['RegisteredPort'] = ((df['SHIELD_DestinationPort'] > 1023) & (df['SHIELD_DestinationPort'] <= 49151)).astype(int)
        df['DynamicPort'] = (df['SHIELD_DestinationPort'] > 49151).astype(int)
        df = df.drop(['SHIELD_DestinationPort'], axis=1)

    # Core Ratio Features
    if 'Cap_Total_Fwd_Packets' in df.columns and 'Nat_Total_Backward_Packets' in df.columns:
        tot_pkts = df['Cap_Total_Fwd_Packets'] + df['Nat_Total_Backward_Packets']
        df['Total_Packets'] = tot_pkts
        df['Fwd_Pkt_Ratio'] = df['Cap_Total_Fwd_Packets'] / (tot_pkts + 1e-9)
        
        tot_bytes = df.get('Cap_Total_Length_of_Fwd_Packets', 0) + df.get('Nat_Total_Length_of_Bwd_Packets', 0)
        df['Total_Bytes'] = tot_bytes
        df['Fwd_Byte_Ratio'] = df.get('Cap_Total_Length_of_Fwd_Packets', 0) / (tot_bytes + 1e-9)
        
        # Bytes per packet
        df['Global_Avg_Packet_Size'] = tot_bytes / (tot_pkts + 1e-9)

        # Header ratios
        df['Header_Fwd_Ratio'] = df.get('Cap_Fwd_Header_Length', 0) / (df.get('Nat_Bwd_Header_Length', 0) + 1e-9)

    return df

print("Loading data...")
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

train = preprocess_advanced(train)
test = preprocess_advanced(test)

y_raw = train['Label']
X = train.drop(['id', 'Label'], axis=1, errors='ignore')
test_ids = test['id']
X_test = test.drop(['id'], axis=1, errors='ignore')

le = LabelEncoder()
y = le.fit_transform(y_raw)

# Drop top drifting features 
X_train_adv = pd.concat([X, X_test])
y_train_adv = np.array([0]*len(X) + [1]*len(X_test))

print("Running Adversarial Validation to drop drifted features...")
adv_model = lgb.LGBMClassifier(learning_rate=0.05, n_estimators=100, random_state=42, verbose=-1, n_jobs=-1)
adv_model.fit(X_train_adv, y_train_adv)

importances = pd.Series(adv_model.feature_importances_, index=X.columns)
to_drop = importances.nlargest(6).index.tolist()
print(f"Dropping 6 drifting features: {to_drop}")

X = X.drop(columns=to_drop)
X_test = X_test.drop(columns=to_drop)

print("Training Feature-Engineered Balanced Model...")
model = lgb.LGBMClassifier(
    learning_rate=0.01, 
    n_estimators=1500, 
    max_depth=7, 
    num_leaves=80,
    class_weight='balanced', 
    subsample=0.85, 
    colsample_bytree=0.85, 
    reg_alpha=5.0, 
    random_state=42, 
    verbose=-1, 
    n_jobs=-1
)

model.fit(X, y)
print("Predicting on Test set...")
preds = model.predict(X_test)
final_preds = le.inverse_transform(preds)

submission = pd.DataFrame({'id': test_ids, 'Label': final_preds})
submission.to_csv('submission_engineered.csv', index=False)
