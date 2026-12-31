"""DGA Watch: Streamlit SOC dashboard (Member 4).
Run:  streamlit run app.py
"""
import html
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analyzer import get_analyzer, normalise
from sample_data import generate
from sources import ReplaySource, SnifferSource, parse_domain_text

st.set_page_config(page_title="DGA Watch", page_icon="🛰️", layout="wide")

RED = "229,72,77"
TEAL = "#4FB6A3"
MAX_ROWS = 2000
SAMPLE_FILE = Path(__file__).with_name("sample_domains.txt")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;600&family=JetBrains+Mono:wght@500;700&display=swap');
html, body, [class*="st-"], .stMarkdown { font-family: 'IBM Plex Sans', system-ui, sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1300px; }
.hm { font-family: 'JetBrains Mono', Consolas, monospace; font-weight: 700;
      font-size: 1.35rem; letter-spacing: .02em; word-break: break-all; }
.hm.small { font-size: 1.05rem; }
.hm span { padding: 3px 1px; border-radius: 2px; }
.hm .dot { opacity: .45; padding: 3px 0; }
.hit { display:flex; justify-content:space-between; align-items:center; gap:1rem;
       border-left: 4px solid rgb(%s); padding: .55rem .9rem; margin-bottom:.5rem;
       background: rgba(255,255,255,.03); }
.hit .meta { text-align:right; font-size:.85rem; opacity:.75; white-space:nowrap; }
.hit .meta b { font-size:1.15rem; opacity:1; color: rgb(%s); }
.legend { height:10px; border-radius:5px; width:220px;
          background: linear-gradient(90deg, rgba(%s,0.05), rgba(%s,0.9)); }
</style>""" % (RED, RED, RED, RED), unsafe_allow_html=True)


def heatmap_html(domain, imp, small=False):
    parts = []
    for ch, a in zip(domain, imp):
        c = html.escape(ch)
        if ch == ".":
            parts.append(f'<span class="dot">{c}</span>')
        else:
            colour = "#fff" if a > 0.45 else "inherit"
            parts.append(f'<span style="background:rgba({RED},{0.06 + 0.84 * a:.2f});'
                         f'color:{colour}">{c}</span>')
    return f'<div class="hm{" small" if small else ""}">{"".join(parts)}</div>'


# ---------- state ----------
ss = st.session_state
ss.setdefault("rows", [])
ss.setdefault("source", None)
ss.setdefault("live_on", False)
ss.setdefault("cache", {})
ss.setdefault("last_seen", {})
ss.setdefault("checked", None)
if "analyze_fn" not in ss:
    ss.analyze_fn, ss.analyzer_name = get_analyzer()


def analyse(domain):
    """Score one domain (cached); returns dict with score/importance/ms."""
    if domain not in ss.cache:
        t0 = time.perf_counter()
        res = normalise(domain, ss.analyze_fn(domain))
        res["ms"] = (time.perf_counter() - t0) * 1000
        if len(ss.cache) > 5000:
            ss.cache.clear()
        ss.cache[domain] = res
    return ss.cache[domain]


# ---------- sidebar ----------
with st.sidebar:
    st.header("DGA Watch")
    st.caption(f"Analyzer: {ss.analyzer_name}")
    kind = st.radio("Domain source",
                    ["Mock stream", "Replay file", "Live sniffing"], key="source_kind")
    threshold = st.slider("Flag when score is at least", 0.05, 0.99, 0.50, 0.01)

    domains, rate, iface = None, 3.0, None
    if kind in ("Mock stream", "Replay file"):
        rate = st.slider("Domains per second", 1, 30, 3)
    if kind == "Replay file":
        up = st.file_uploader("Domain list (one per line, .txt or .csv)", type=["txt", "csv"])
        if up is not None:
            domains = parse_domain_text(up.getvalue().decode("utf-8", errors="ignore"))
        elif SAMPLE_FILE.exists():
            domains = parse_domain_text(SAMPLE_FILE.read_text())
            st.caption(f"Using bundled sample_domains.txt ({len(domains)} domains)")
    if kind == "Live sniffing":
        iface = st.text_input("Network interface (leave empty for default)")
        st.caption("Needs admin/root rights, and Npcap on Windows.")

    c1, c2 = st.columns(2)
    start = c1.button("Start", type="primary")
    stop = c2.button("Stop")
    if st.button("Clear results"):
        ss.rows, ss.cache, ss.last_seen = [], {}, {}

    if start:
        if ss.source:
            ss.source.stop()
        if kind == "Mock stream":
            ss.source = ReplaySource(generate(300, seed=int(time.time())), rate, loop=True)
        elif kind == "Replay file":
            ss.source = ReplaySource(domains or [], rate, loop=True)
        else:
            ss.source = SnifferSource(iface)
        ss.source.start()
        ss.live_on = True
    if stop and ss.source:
        ss.source.stop()
        ss.live_on = False

    st.divider()
    st.caption("Heatmap key: the darker the red, the more that character pushed the model towards DGA.")
    st.markdown('<div class="legend"></div>', unsafe_allow_html=True)

# ---------- header ----------
st.title("DGA Watch")
st.caption("DNS queries scored by the 1D-CNN + Bi-LSTM detector. Red characters explain why a name looks generated.")

with st.expander("Check a single domain"):
    with st.form("single"):
        d = st.text_input("Domain", placeholder="xk3jq9vbz0pl.com")
        go_btn = st.form_submit_button("Analyze")
    if go_btn and d.strip():
        ss.checked = d.strip().lower()
    if ss.checked:
        r = analyse(ss.checked)
        st.markdown(heatmap_html(ss.checked, r["importance"]), unsafe_allow_html=True)
        verdict = "DGA" if r["score"] >= threshold else "Legitimate"
        st.write(f"**{verdict}** with score {r['score']:.3f} ({r['ms']:.1f} ms)")


# ---------- live section ----------
def ingest():
    src = ss.source
    if not src:
        return
    now = time.time()
    for dom in src.drain(40):
        if src.dedupe and now - ss.last_seen.get(dom, 0) < 300:
            continue
        ss.last_seen[dom] = now
        r = analyse(dom)
        ss.rows.append({"time": datetime.now(), "domain": dom, "score": r["score"],
                        "importance": r["importance"], "ms": r["ms"]})
    del ss.rows[:-MAX_ROWS]


@st.fragment(run_every=1.0 if ss.live_on else None)
def live_view():
    src = ss.source
    ingest()
    if src and src.error:
        st.error(src.error)
        if ss.live_on:
            ss.live_on = False
            st.rerun()  # full rerun stops the refresh timer; the error stays visible
    if src and ss.live_on and not src.running and src.queue.empty():
        ss.live_on = False
        st.rerun()

    df = pd.DataFrame(ss.rows)
    total = len(df)
    flagged = int((df["score"] >= threshold).sum()) if total else 0
    state = "Running" if ss.live_on else "Stopped"
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Status", state)
    k2.metric("Queries analyzed", f"{total:,}")
    k3.metric("Flagged as DGA", f"{flagged:,}")
    k4.metric("Flag rate", f"{(flagged / total * 100) if total else 0:.1f}%")
    k5.metric("Avg time per query", f"{df['ms'].mean() if total else 0:.1f} ms")

    if not total:
        st.info("No queries yet. Pick a source in the sidebar and press Start. "
                "Use Mock stream to try the dashboard without any network access.")
        return

    st.subheader("Flagged domains")
    hits = df[df["score"] >= threshold].tail(8).iloc[::-1]
    if hits.empty:
        st.write("Nothing flagged at this threshold.")
    for _, row in hits.iterrows():
        st.markdown(
            f'<div class="hit">{heatmap_html(row["domain"], row["importance"], small=True)}'
            f'<div class="meta"><b>{row["score"]:.2f}</b><br>{row["time"]:%H:%M:%S}</div></div>',
            unsafe_allow_html=True)

    left, right = st.columns(2)
    recent = df.tail(300)
    flag = recent["score"] >= threshold
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recent["time"][~flag], y=recent["score"][~flag], mode="markers",
                             name="Legitimate", marker=dict(color=TEAL, size=6)))
    fig.add_trace(go.Scatter(x=recent["time"][flag], y=recent["score"][flag], mode="markers",
                             name="Flagged", marker=dict(color=f"rgb({RED})", size=8),
                             text=recent["domain"][flag], hovertemplate="%{text}<br>%{y:.2f}"))
    fig.add_hline(y=threshold, line_dash="dash", line_color="#8CA0AE")
    fig.update_layout(title="DGA score of each query", template="plotly_dark", height=320,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      yaxis=dict(range=[0, 1.02], title="score"), margin=dict(t=40, b=10))
    left.plotly_chart(fig)

    b = df.assign(bucket=df["time"].dt.floor("10s"), flagged=df["score"] >= threshold)
    counts = (b.groupby(["bucket", "flagged"]).size().unstack(fill_value=0)
              .reindex(columns=[False, True], fill_value=0))
    fig2 = go.Figure()
    fig2.add_bar(x=counts.index, y=counts[False], name="Legitimate", marker_color=TEAL)
    fig2.add_bar(x=counts.index, y=counts[True], name="Flagged",
                 marker_color=f"rgb({RED})")
    fig2.update_layout(barmode="stack", title="Queries per 10 seconds", template="plotly_dark",
                       height=320, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                       margin=dict(t=40, b=10))
    right.plotly_chart(fig2)

    st.subheader("Recent queries")
    log = df.tail(100).iloc[::-1].copy()
    log["verdict"] = log["score"].apply(lambda s: "DGA" if s >= threshold else "Legitimate")
    log["time"] = log["time"].dt.strftime("%H:%M:%S")
    st.dataframe(log[["time", "domain", "verdict", "score", "ms"]], hide_index=True,
                 column_config={"score": st.column_config.ProgressColumn(
                                    "score", min_value=0.0, max_value=1.0, format="%.2f"),
                                "ms": st.column_config.NumberColumn("ms", format="%.1f")})
    st.download_button("Download results (CSV)",
                       df.drop(columns="importance").to_csv(index=False),
                       "dga_results.csv", "text/csv")


live_view()
