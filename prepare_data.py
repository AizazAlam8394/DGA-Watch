import os
import math
from collections import Counter
import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from tokenizer import clean_domain, encode, MAX_LEN

RAW_DIR = "raw_data"
OUT_DIR = "processed_data"
os.makedirs(OUT_DIR, exist_ok=True)

SAMPLES_PER_CLASS = 20000
RANDOM_SEED = 42


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts = Counter(s)
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def extract_lexical_features(domain_series: pd.Series) -> pd.DataFrame:
    vowels = set("aeiou")
    consonants = set("bcdfghjklmnpqrstvwxyz")
    lengths, entropies, vc_ratios, digit_counts = [], [], [], []

    for d in domain_series:
        d = str(d)
        length = len(d)
        v_count = sum(1 for ch in d if ch in vowels)
        c_count = sum(1 for ch in d if ch in consonants)
        d_count = sum(1 for ch in d if ch.isdigit())

        lengths.append(length)
        entropies.append(shannon_entropy(d))
        vc_ratios.append(v_count / (c_count + 1e-5))
        digit_counts.append(d_count)

    return pd.DataFrame({
        "length": lengths,
        "entropy": entropies,
        "vc_ratio": vc_ratios,
        "digit_count": digit_counts,
    })


def load_dga_smart(dga_path: str) -> pd.DataFrame:
    """Automatically detects columns in dga_domains_sample.csv or dga_domains_full.csv."""
    df_raw = pd.read_csv(dga_path)
    print(f"   Detected DGA CSV shape: {df_raw.shape} | Columns: {list(df_raw.columns)}")

    # Case 1: Standard chrmor format -> columns ['dga', 'domain', 'host', 'subclass']
    if "dga" in df_raw.columns and "domain" in df_raw.columns:
        # Check what unique values are in 'dga' column (e.g., 'dga' vs 'legit'/'alexa')
        dga_col_vals = df_raw["dga"].astype(str).str.lower().str.strip()
        df_dga = df_raw[dga_col_vals.isin(["dga", "1", "true", "malicious"])].copy()
        # If none matched, take rows that are NOT 'legit' or 'alexa'
        if len(df_dga) == 0:
            df_dga = df_raw[~dga_col_vals.isin(["legit", "alexa", "benign", "0", "false"])].copy()
        df_dga["raw_domain"] = df_dga["domain"]
        df_dga["family"] = df_dga["subclass"].astype(str) if "subclass" in df_dga.columns else "dga_unknown"

    # Case 2: Any CSV with a 'domain' or 'host' column
    elif "domain" in df_raw.columns or "host" in df_raw.columns:
        col = "domain" if "domain" in df_raw.columns else "host"
        df_dga = df_raw.copy()
        df_dga["raw_domain"] = df_dga[col]
        df_dga["family"] = df_dga["subclass"].astype(str) if "subclass" in df_dga.columns else "dga_unknown"

    # Case 3: Headerless CSV (e.g. col 0 = label/family, col 1 = domain, OR single column of domains)
    else:
        df_no_hdr = pd.read_csv(dga_path, header=None)
        if df_no_hdr.shape[1] >= 2:
            # Find whichever column contains dots '.' like a domain name
            dot_counts = [df_no_hdr[c].astype(str).str.contains(r"\.", regex=True).sum() for c in df_no_hdr.columns]
            dom_col = int(np.argmax(dot_counts))
            df_dga = pd.DataFrame({
                "raw_domain": df_no_hdr[dom_col],
                "family": df_no_hdr[0].astype(str) if dom_col != 0 else "dga_unknown"
            })
            # Filter out legit/alexa if col 0 has labels
            df_dga = df_dga[~df_dga["family"].str.lower().isin(["legit", "alexa", "benign", "0"])]
        else:
            df_dga = pd.DataFrame({"raw_domain": df_no_hdr[0], "family": "dga_unknown"})

    df_dga["label"] = 1
    return df_dga[["raw_domain", "label", "family"]]


def load_and_prepare():
    print("1. Loading raw datasets...")
    tranco_path = os.path.join(RAW_DIR, "top-1m.csv")
    df_benign = pd.read_csv(tranco_path, names=["rank", "raw_domain"])
    df_benign["label"] = 0
    df_benign["family"] = "benign"

    # Automatically pick dga_domains_full.csv or dga_domains_sample.csv
    dga_path = os.path.join(RAW_DIR, "dga_domains_sample.csv")
    if not os.path.exists(dga_path):
        dga_path = os.path.join(RAW_DIR, "dga_domains_full.csv")

    df_dga = load_dga_smart(dga_path)

    print("2. Cleaning core domains with tldextract...")
    df_benign["clean_domain"] = df_benign["raw_domain"].apply(clean_domain)
    df_dga["clean_domain"] = df_dga["raw_domain"].apply(clean_domain)

    df_benign = df_benign[df_benign["clean_domain"].str.len() >= 2].drop_duplicates(subset=["clean_domain"])
    df_dga = df_dga[df_dga["clean_domain"].str.len() >= 2].drop_duplicates(subset=["clean_domain"])

    print(f"   Cleaned counts -> Benign: {len(df_benign):,} | DGA: {len(df_dga):,}")

    n_samples = min(SAMPLES_PER_CLASS, len(df_benign), len(df_dga))
    print(f"3. Sampling {n_samples:,} benign and {n_samples:,} DGA domains...")
    df_benign_bal = df_benign[["raw_domain", "clean_domain", "label", "family"]].sample(n=n_samples, random_state=RANDOM_SEED)
    df_dga_bal = df_dga[["raw_domain", "clean_domain", "label", "family"]].sample(n=n_samples, random_state=RANDOM_SEED)

    df_all = pd.concat([df_benign_bal, df_dga_bal], ignore_index=True)
    df_all = df_all.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    print("4. Extracting lexical features (length, entropy, vowel/consonant ratio, digits)...")
    lex_df = extract_lexical_features(df_all["clean_domain"])
    df_all = pd.concat([df_all, lex_df], axis=1)

    print("5. Creating stratified 80% Train / 10% Val / 10% Test splits...")
    train_df, temp_df = train_test_split(df_all, test_size=0.20, stratify=df_all["label"], random_state=RANDOM_SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=RANDOM_SEED)

    train_df.to_csv(os.path.join(OUT_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(OUT_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(OUT_DIR, "test.csv"), index=False)

    print("6. Encoding character tensors [N, 60]...")
    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        X_tensor = torch.stack([encode(d) for d in split_df["clean_domain"]])
        y_tensor = torch.tensor(split_df["label"].values, dtype=torch.long)
        torch.save({"X": X_tensor, "y": y_tensor}, os.path.join(OUT_DIR, f"{split_name}_tensors.pt"))
        print(f"   Saved {split_name}_tensors.pt -> X: {X_tensor.shape}, y: {y_tensor.shape}")

    print("\nPhase 1 Complete! Share 'tokenizer.py' and 'processed_data/' with Member 1 & Member 2.")


if __name__ == "__main__":
    load_and_prepare()