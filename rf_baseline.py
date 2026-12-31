import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score, roc_auc_score, accuracy_score

DATA_DIR = "processed_data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

FEATURE_COLS = ["length", "entropy", "vc_ratio", "digit_count"]


def train_random_forest():
    print("1. Loading train and validation splits...")
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    val_df = pd.read_csv(os.path.join(DATA_DIR, "val.csv"))

    X_train, y_train = train_df[FEATURE_COLS], train_df["label"]
    X_val, y_val = val_df[FEATURE_COLS], val_df["label"]

    print(f"   Train samples: {len(X_train):,} | Val samples: {len(X_val):,}")

    print("2. Training Random Forest baseline...")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)

    print("\n3. Feature Importances (Which lexical feature mattered most):")
    for feat, imp in sorted(zip(FEATURE_COLS, rf.feature_importances_), key=lambda x: x[1], reverse=True):
        print(f"   {feat:15s}: {imp:.4f}")

    print("\n4. Validation Results (Classical ML Baseline):")
    val_preds = rf.predict(X_val)
    val_probs = rf.predict_proba(X_val)[:, 1]
    print(classification_report(y_val, val_preds, target_names=["Benign", "DGA"], digits=4))
    print(f"Validation Accuracy : {accuracy_score(y_val, val_preds):.4f}")
    print(f"Validation Macro F1 : {f1_score(y_val, val_preds, average='macro'):.4f}")
    print(f"Validation ROC-AUC  : {roc_auc_score(y_val, val_probs):.4f}")

    save_path = os.path.join(MODEL_DIR, "rf_baseline.pkl")
    joblib.dump(rf, save_path)
    print(f"\nPhase 2/3 Complete! Saved baseline model to: {save_path}")


if __name__ == "__main__":
    train_random_forest()