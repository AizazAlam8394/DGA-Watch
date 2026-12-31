"""Generates sample_domains.txt: a mix of legitimate-looking and DGA-looking names.
Run:  python sample_data.py
Replace the file with real test-split domains from Member 3 for the final demo."""
import random
import string

LEGIT = ("google facebook youtube amazon wikipedia twitter linkedin netflix github "
         "microsoft apple reddit stackoverflow cloudflare spotify dropbox paypal ebay "
         "bbc cnn nytimes medium wordpress adobe oracle ibm salesforce zoom slack "
         "airbnb uber booking tripadvisor imdb pinterest twitch yahoo bing duckduckgo "
         "mozilla python nodejs docker kubernetes ubuntu debian archlinux").split()
TLDS = ["com", "net", "org", "io", "co"]
CONS = "bcdfghjklmnpqrstvwxz"


def dga_name(rng):
    style = rng.choice(["random", "consonant", "digits", "hex"])
    n = rng.randint(10, 22)
    if style == "random":
        s = "".join(rng.choices(string.ascii_lowercase, k=n))
    elif style == "consonant":
        s = "".join(rng.choices(CONS, k=n))
    elif style == "digits":
        s = "".join(rng.choices(string.ascii_lowercase + string.digits, k=n))
    else:
        s = "".join(rng.choices("0123456789abcdef", k=n + 6))
    return f"{s}.{rng.choice(TLDS + ['biz', 'info', 'ru', 'xyz'])}"


def generate(n=200, dga_ratio=0.35, seed=7):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        if rng.random() < dga_ratio:
            out.append(dga_name(rng))
        else:
            host = rng.choice(LEGIT)
            sub = rng.choice(["", "", "www.", "mail.", "cdn."])
            out.append(f"{sub}{host}.{rng.choice(TLDS)}")
    return out


if __name__ == "__main__":
    with open("sample_domains.txt", "w") as f:
        f.write("# one domain per line; used by replay mode\n")
        f.write("\n".join(generate()) + "\n")
    print("wrote sample_domains.txt")
