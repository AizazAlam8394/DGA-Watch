import os
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_curve
)
from tokenizer import VOCAB_SIZE, MAX_LEN

DATA_DIR = "processed_data"
MODEL_DIR = "models"
RESULTS_DIR = "eval_results"
os.makedirs(RESULTS_DIR, exist_ok=True)

FEATURE_COLS = ["length", "entropy", "vc_ratio", "digit_count"]


# Must match Member 1's DGADetector architecture
class DGADetector(nn.Module):
    def __init__(self, vocab_size=VOCAB_SIZE, embed_dim=64, hidden_dim=128, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.conv2 = nn.Conv1d(embed_dim, 64, kernel_size=2, padding=1)
        self.conv3 = nn.Conv1d(embed_dim, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv1d(embed_dim, 64, kernel_size=4, padding=2)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(64 * 3, hidden_dim, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 2)

    def forward_from_embeddings(self, emb):
        # emb: [B, 60, 64] -> permute to [B, 64, 60] for Conv1d
        x = emb.permute(0, 2, 1)
        c2 = self.relu(self.conv2(x))[:, :, :MAX_LEN]
        c3 = self.relu(self.conv3(x))[:, :, :MAX_LEN]
        c4 = self.relu(self.conv4(x))[:, :, :MAX_LEN]
        cat = torch.cat([c2, c3, c4], dim=1).permute(0, 2, 1)  # [B, 60, 192]
        lstm_out, _ = self.lstm(cat)
        pooled = torch.max(lstm_out, dim=1)[0]
        return self.fc(self.dropout(pooled))

    def forward(self, x):
        return self.forward_from_embeddings(self.embedding(x))


def measure_cpu_latency_rf(rf_model, X_sample, n_runs=500):
    t0 = time.perf_counter()
    for i in range(n_runs):
        _ = rf_model.predict(X_sample.iloc[[i % len(X_sample)]])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / n_runs


def measure_cpu_latency_dl(dl_model, X_tensor, n_runs=500):
    dl_model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        for i in range(n_runs):
            _ = dl_model(X_tensor[i % len(X_tensor)].unsqueeze(0))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / n_runs


def evaluate_all():
    print("1. Loading held-out test set...")
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    test_tensors = torch.load(os.path.join(DATA_DIR, "test_tensors.pt"), weights_only=True)
    X_test_tab = test_df[FEATURE_COLS]
    X_test_seq = test_tensors["X"]
    y_true = test_df["label"].values

    # --- Evaluate Random Forest ---
    print("2. Evaluating Random Forest Baseline...")
    rf = joblib.load(os.path.join(MODEL_DIR, "rf_baseline.pkl"))
    rf_preds = rf.predict(X_test_tab)
    rf_probs = rf.predict_proba(X_test_tab)[:, 1]
    rf_lat = measure_cpu_latency_rf(rf, X_test_tab)

    results = [{
        "Model": "Random Forest (Baseline)",
        "Precision": precision_score(y_true, rf_preds),
        "Recall": recall_score(y_true, rf_preds),
        "Macro F1": f1_score(y_true, rf_preds, average="macro"),
        "ROC-AUC": roc_auc_score(y_true, rf_probs),
        "CPU Latency (ms/query)": rf_lat
    }]

    # --- Evaluate 1D-CNN + Bi-LSTM if Member 1's checkpoint exists ---
    dl_path = os.path.join(MODEL_DIR, "dga_cnn_bilstm.pt")
    has_dl = os.path.exists(dl_path)
    if has_dl:
        print("3. Evaluating Hybrid 1D-CNN + Bi-LSTM Model...")
        dl_model = DGADetector()
        state = torch.load(dl_path, map_location="cpu", weights_only=True)
        dl_model.load_state_dict(state)
        dl_model.eval()

        with torch.no_grad():
            logits = dl_model(X_test_seq)
            dl_probs = torch.softmax(logits, dim=1)[:, 1].numpy()
            dl_preds = (dl_probs >= 0.5).astype(int)

        dl_lat = measure_cpu_latency_dl(dl_model, X_test_seq)
        results.append({
            "Model": "1D-CNN + Bi-LSTM (Ours)",
            "Precision": precision_score(y_true, dl_preds),
            "Recall": recall_score(y_true, dl_preds),
            "Macro F1": f1_score(y_true, dl_preds, average="macro"),
            "ROC-AUC": roc_auc_score(y_true, dl_probs),
            "CPU Latency (ms/query)": dl_lat
        })
    else:
        print(f"3. Note: '{dl_path}' not found yet. Generating Random Forest report only.")

    summary_df = pd.DataFrame(results)
    print("\n=== FINAL TEST BENCHMARK SUMMARY ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    summary_df.to_csv(os.path.join(RESULTS_DIR, "benchmark_summary.csv"), index=False)

    # --- Save ROC Curve Plot ---
    plt.figure(figsize=(6.5, 5), dpi=200)
    fpr_rf, tpr_rf, _ = roc_curve(y_true, rf_probs)
    plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {roc_auc_score(y_true, rf_probs):.4f})", lw=2)
    if has_dl:
        fpr_dl, tpr_dl, _ = roc_curve(y_true, dl_probs)
        plt.plot(fpr_dl, tpr_dl, label=f"1D-CNN + Bi-LSTM (AUC = {roc_auc_score(y_true, dl_probs):.4f})", lw=2.2)
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve Comparison on Held-Out Test Set")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_comparison.png"))
    plt.close()

    # --- Save Confusion Matrix Plot ---
    cols = 2 if has_dl else 1
    fig, axes = plt.subplots(1, cols, figsize=(5 * cols, 4.2), dpi=200)
    if not has_dl:
        axes = [axes]
    ConfusionMatrixDisplay(confusion_matrix(y_true, rf_preds), display_labels=["Benign", "DGA"]).plot(ax=axes[0], colorbar=False)
    axes[0].set_title("Random Forest Baseline")
    if has_dl:
        ConfusionMatrixDisplay(confusion_matrix(y_true, dl_preds), display_labels=["Benign", "DGA"]).plot(ax=axes[1], colorbar=False)
        axes[1].set_title("1D-CNN + Bi-LSTM (Ours)")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrices.png"))
    plt.close()

    print(f"\nSaved plots and CSV to '{RESULTS_DIR}/'!")


if __name__ == "__main__":
    evaluate_all()