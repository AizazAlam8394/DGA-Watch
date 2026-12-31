# DGA Watch: dashboard and network layer (Member 4)

## Files
| File | Purpose |
| --- | --- |
| `app.py` | Streamlit SOC dashboard: KPIs, red character heatmap, Plotly charts, log, CSV export |
| `sources.py` | `SnifferSource` (Scapy, UDP 53) and `ReplaySource` (saved list / mock stream) |
| `analyzer.py` | Bridge to Member 2's `analyze(domain)`; falls back to a mock with the same output shape |
| `sample_data.py` | Makes `sample_domains.txt` for replay mode |

## Run
```
pip install -r requirements.txt
streamlit run app.py
```
Start with **Mock stream** (no network needed), then **Replay file**, then **Live sniffing**.

## Live sniffing
- Windows: install Npcap (tick "WinPcap API-compatible mode"), open the terminal **as Administrator**.
- Linux/macOS: `sudo streamlit run app.py` (use the full path to streamlit/venv python if sudo cannot find it).
- To generate test traffic while sniffing, run `nslookup xk3jq9vbz0pl.com` in another terminal.
- If capture fails, the dashboard shows the reason; switch the source to **Replay file**.

## Connecting Member 2's model (day 4)
Put the module that defines `analyze(domain)` next to `app.py`. Default module name is `inference`;
for another name set `DGA_ANALYZE_MODULE` (e.g. `set DGA_ANALYZE_MODULE=dga_infer`). The sidebar shows
whether the real model or the mock is in use.
Expected return: `{"label": "DGA"|"Legit", "score": P(DGA) in 0..1, "char_importance": [0..1 per character]}`.
The dashboard flags on `score >= threshold` (sidebar slider, default 0.50). If Member 2's importance list is
for the padded 60-char input or the registered domain only, it is aligned to the start of the shown domain; agree on this with Member 2.

## Demo tips
- For the demo, replace `sample_domains.txt` with real DGA and legitimate test-split domains from Member 3.
- Keep Replay file ready as the fallback; it needs no admin rights.
