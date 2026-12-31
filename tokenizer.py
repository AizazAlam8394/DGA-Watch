import torch
import tldextract

# Fixed vocabulary: 0 = PAD, 1 = UNK, 2..38 = a-z, 0-9, '-'
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-"
PAD_IDX = 0
UNK_IDX = 1
MAX_LEN = 60

CHAR2IDX = {ch: idx + 2 for idx, ch in enumerate(CHARS)}
IDX2CHAR = {idx: ch for ch, idx in CHAR2IDX.items()}
IDX2CHAR[PAD_IDX] = ""
IDX2CHAR[UNK_IDX] = "?"
VOCAB_SIZE = len(CHARS) + 2  # 39 tokens total


def clean_domain(raw_domain: str) -> str:
    """Strips subdomains (www) and TLDs (.com, .net) to isolate the core domain."""
    if not isinstance(raw_domain, str):
        return ""
    raw_domain = raw_domain.strip().lower()
    ext = tldextract.extract(raw_domain)
    # Use the registered second-level domain; fallback to raw string if parsing yields empty
    core = ext.domain if ext.domain else raw_domain.split(".")[0]
    return core


def encode(domain: str, max_len: int = MAX_LEN) -> torch.LongTensor:
    """
    Interface Contract:
    Converts a raw domain string into a fixed-length LongTensor of shape [60].
    """
    core = clean_domain(domain)
    tokens = [CHAR2IDX.get(ch, UNK_IDX) for ch in core[:max_len]]
    # Pad with zeros up to max_len (60)
    if len(tokens) < max_len:
        tokens += [PAD_IDX] * (max_len - len(tokens))
    return torch.tensor(tokens, dtype=torch.long)


if __name__ == "__main__":
    # Quick sanity check to verify interface output
    for test_d in ["www.google.com", "xk92mfa81q.com", "purple-cloud-jump.net"]:
        tensor_out = encode(test_d)
        print(f"{test_d:25s} -> clean: '{clean_domain(test_d):18s}' | shape: {tensor_out.shape} | dtype: {tensor_out.dtype}")