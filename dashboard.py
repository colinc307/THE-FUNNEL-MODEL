"""Phase 4: Funnel Model live dashboard (Streamlit).   Run:  streamlit run dashboard.py

PAPER SIGNALS ONLY. Nothing here places orders: Kalshi is read through public GET endpoints
(kalshi_client.py has no order code), Coinbase/Kraken/Bitstamp through public market data.

Live sections refresh with st.fragment(run_every=...):
  * price, countdown and signal every 1 s (feeds.py polled in a background thread)
  * candles, probability gauge and order flow every 2 s
The lower section (results, recorder stats, paper P&L) reads the recorder's SQLite database.
"""
import collections
import json
import threading
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots
from zoneinfo import ZoneInfo

import config
import db
import orderflow as of
from features import baseline_prob
from feeds import FEEDS, SpotFeeds
from kalshi_client import KalshiClient
from paper import latest_prediction
from strategy import signal

UP, DOWN, AMBER, BLUE, MUTED = "#22b35e", "#e5534b", "#e8a33d", "#4c8dff", "#9aa0a6"
PANEL = "#15171c"
CB = "https://api.exchange.coinbase.com"
TZ = ZoneInfo(config.TIMEZONE)
WINDOW = 900  # seconds per KXBTC15M window

st.set_page_config(page_title="Funnel Model · live", page_icon="📈", layout="wide")
st.markdown(f"""
<style>
.block-container{{padding-top:3rem;max-width:1500px}}
.card{{background:{PANEL};border:1px solid #2a2e37;border-radius:12px;padding:16px 18px;height:100%}}
.card .k{{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:{MUTED};margin-bottom:4px}}
.card .big{{font-size:42px;font-weight:800;line-height:1.05;font-variant-numeric:tabular-nums}}
.card .mid{{font-size:26px;font-weight:800}}
.card .sub{{color:{MUTED};font-size:14px;margin-top:4px}}
.up{{color:{UP}}}.down{{color:{DOWN}}}.amber{{color:{AMBER}}}.muted{{color:{MUTED}}}
.tag{{display:inline-block;border:1px solid #6b5220;color:{AMBER};border-radius:999px;padding:2px 10px;font-size:12px}}
.grade{{display:inline-block;background:#23262d;border-radius:6px;padding:0 8px;font-weight:800;margin-left:8px}}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ live spot (one per server)
class LiveSpot:
    """Polls feeds.py (Coinbase, Kraken, Bitstamp) once a second in a background thread."""

    def __init__(self):
        self.feeds = SpotFeeds()
        self.history = collections.deque(maxlen=3600)   # (ts, composite)
        self.last = {}
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        while True:
            t0 = time.time()
            try:
                snap = self.feeds.snapshot()
                self.last = snap
                if snap["spot_composite"] is not None:
                    self.history.append((t0, snap["spot_composite"]))
            except Exception:  # noqa: BLE001 - keep the thread alive through any network error
                pass
            time.sleep(max(0.0, 1.0 - (time.time() - t0)))

    def price(self):
        return self.history[-1] if self.history else (None, None)


@st.cache_resource
def live_spot():
    return LiveSpot()


@st.cache_resource
def kalshi():
    return KalshiClient()


@st.cache_resource
def http():
    s = requests.Session()
    s.headers["User-Agent"] = "funnel-model-research"
    return s


# ------------------------------------------------------------------ public data (cached briefly)
@st.cache_data(ttl=2, show_spinner=False)
def active_market(bucket):
    return kalshi().active_market()


@st.cache_data(ttl=2, show_spinner=False)
def candles(bucket):
    r = http().get(f"{CB}/products/BTC-USD/candles", params={"granularity": 60}, timeout=config.HTTP_TIMEOUT)
    r.raise_for_status()
    df = pd.DataFrame(r.json(), columns=["ts", "low", "high", "open", "close", "volume"]).sort_values("ts")
    return df.tail(75).reset_index(drop=True)


def sigma_from_candles(df):
    """Volatility per sqrt(second) from the last 15 one-minute closes (same units as features.py)."""
    r = np.diff(np.log(df["close"].to_numpy()[-16:]))
    return float(np.sqrt(np.mean(r ** 2) / 60.0)) if len(r) >= 5 else None


def _trades_page(after=None):
    params = {"limit": 1000, **({"after": after} if after else {})}
    r = http().get(f"{CB}/products/BTC-USD/trades", params=params, timeout=config.HTTP_TIMEOUT)
    if r.status_code == 429:           # public rate limit: try again on the next refresh
        return [], None, False
    r.raise_for_status()
    return of.parse_coinbase_trades(r.json()), r.headers.get("cb-after"), True


def fetch_trades(keep_since, pages_per_run=6):
    """Accumulate Coinbase trades in st.session_state["trades"].

    Each refresh: newest pages until they overlap what we already hold, then a few older pages
    from the saved cb-after cursor until history reaches `keep_since`.
    """
    ss = st.session_state
    store = ss.setdefault("trades", {})
    known = max(store) if store else None
    after = None
    for _ in range(pages_per_run):           # forward: catch up to the newest trades
        page, cursor, ok = _trades_page(after)
        if not ok or not page:
            break
        of.merge(store, page)
        ss.setdefault("back_cursor", cursor)
        if known is None or page[0]["id"] <= known or not cursor:
            break
        after = cursor
    for _ in range(pages_per_run):           # backward: fill history back to keep_since
        cur = ss.get("back_cursor")
        if not cur or (store and min(t["ts"] for t in store.values()) <= keep_since):
            break
        page, cursor, ok = _trades_page(cur)
        if not ok or not page:
            break
        of.merge(store, page)
        ss["back_cursor"] = cursor
    of.merge(store, [], keep_since=keep_since)


# ------------------------------------------------------------------ helpers
def usd(v, d=2):
    return "--" if v is None else f"${v:,.{d}f}"


def clock(secs):
    s = max(0, int(secs))
    return f"{s // 60:02d}:{s % 60:02d}"


def card(label, body, sub=""):
    st.markdown(f'<div class="card"><div class="k">{label}</div>{body}'
                f'{f"<div class=sub>{sub}</div>" if sub else ""}</div>', unsafe_allow_html=True)


def model_probability(m, spot, choice):
    """P(UP) for the chosen model. Baseline is recomputed live; lr/gbm use the recorder's data."""
    secs_left = m["close_ts"] - time.time()
    if choice == "baseline":
        try:
            sig = sigma_from_candles(candles(int(time.time() // 2)))
        except requests.RequestException:
            sig = None
        if sig is None or spot is None:
            return None, "baseline: waiting for candles / spot"
        p = float(baseline_prob(spot, m["floor_strike"], sig, secs_left))
        return p, f"baseline, live (σ {sig * np.sqrt(60) * 100:.3f}% per min)"
    conn = db.connect()
    try:
        row = latest_prediction(conn, choice)
    except SystemExit:                       # models/<name>.joblib missing
        return None, f"{choice}: run `python model.py` first"
    finally:
        conn.close()
    if row is None or row.get("ticker") != m["ticker"] or time.time() - row["ts"] > 30:
        return None, f"{choice}: needs `python recorder.py` running"
    return float(row["model_prob"]), f"{choice} (recorder snapshot {time.time() - row['ts']:.0f}s ago)"


# ------------------------------------------------------------------ page
st.markdown('<span style="font-size:24px;font-weight:800">Funnel Model</span> &nbsp;'
            '<span class="tag">Paper signals only · no orders</span>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Settings")
    models = ["baseline", "lr", "gbm"]
    st.radio("Model", models, key="model", horizontal=True,
             index=models.index(config.PAPER_MODEL) if config.PAPER_MODEL in models else 0,
             help="baseline: lognormal model recomputed live from spot and 1-min volatility. "
                  "lr / gbm: saved models from model.py, fed by the recorder's snapshots.")
    st.slider("Edge threshold (¢ per contract, after fee)", 0.0, 10.0,
              float(config.EDGE_THRESHOLD * 100), 0.5, key="thr_c")
    st.caption(f"Signal = model P − ask − Kalshi taker fee ({config.CONTRACTS_PER_TRADE} contracts) "
               "> threshold. Grade A if edge ≥ 2× threshold, else B. Order flow is context only.")

live_spot()  # start the feeds on first load


@st.fragment(run_every=1)
def live_top():
    now = time.time()
    try:
        m = active_market(int(now // 2))
    except Exception as e:  # noqa: BLE001
        st.error(f"Kalshi unreachable: {e}")
        return
    if m is None or m["close_ts"] <= now:
        active_market.clear()
        st.info("No open KXBTC15M window right now (between windows or Kalshi maintenance).")
        return
    m = {**m, "open_ts": m["close_ts"] - WINDOW}
    st.session_state["market"] = m
    _, spot = live_spot().price()
    n_ok = live_spot().last.get("feeds_ok", 0)
    strike, secs_left = m["floor_strike"], m["close_ts"] - now
    c1, c2, c3 = st.columns([1.25, 1, 1.35])
    with c1:
        if spot is None:
            card("BTC live · composite", '<div class="big muted">connecting…</div>')
        else:
            d = spot - strike
            cls = "up" if d >= 0 else "down"
            card(f"BTC live · {n_ok}/{len(FEEDS)} exchanges",
                 f'<div class="big {cls}">{usd(spot)}</div>',
                 f'<span class="{cls}">{"▲" if d >= 0 else "▼"} {"+" if d >= 0 else "−"}{usd(abs(d))} '
                 f'({d / strike * 100:+.3f}%)</span> vs target {usd(strike)}')
    with c2:
        yb, ya = m.get("yes_bid"), m.get("yes_ask")
        q = f"YES {yb * 100:.0f} / {ya * 100:.0f}¢" if yb is not None and ya is not None else "no quote"
        card("Window closes in", f'<div class="big {"amber" if secs_left <= 60 else ""}">{clock(secs_left)}</div>',
             f'{m["ticker"]} · {datetime.fromtimestamp(m["close_ts"], TZ):%H:%M} ET · {q}')
    with c3:
        p, src = model_probability(m, spot, st.session_state.get("model", "baseline"))
        thr = st.session_state.get("thr_c", config.EDGE_THRESHOLD * 100) / 100
        sig = signal(p, m.get("yes_ask"), m.get("no_ask"), secs_left, thr)
        trades = list(st.session_state.get("trades", {}).values())
        ctx = of.flow_context(sig["side"], of.pressure(trades, now, 120))
        if sig["side"]:
            cls = "up" if sig["side"] == "yes" else "down"
            body = f'<div class="mid {cls}">{sig["action"]}<span class="grade">{sig["grade"]}</span></div>'
            sub = f'edge {sig["edge"] * 100:+.1f}¢ / contract after fee · flow {ctx}'
        else:
            body = '<div class="mid amber">NO EDGE</div>'
            e = sig["best_edge"]
            sub = ("no model probability" if p is None else
                   f"under {config.MIN_SECONDS_LEFT:.0f}s left" if secs_left < config.MIN_SECONDS_LEFT else
                   f"best edge {e * 100:+.1f}¢ (need > {thr * 100:.1f}¢)" if e is not None else "no quote")
        card("Paper signal only", body, f'{sub}<br><span class="muted">{src}</span>')


def tv_study(name):
    """'RSI' -> 'RSI@tv-basicstudies'; full TradingView study ids pass through unchanged."""
    return name if ("@" in name or ";" in name) else f"{name}@tv-basicstudies"


def tradingview(height=600):
    cfg = {"autosize": True, "symbol": config.TV_SYMBOL, "interval": config.TV_INTERVAL,
           "timezone": config.TV_TIMEZONE, "theme": "dark", "style": "1", "locale": "en",
           "allow_symbol_change": True, "studies": [tv_study(x) for x in config.TV_STUDIES],
           "container_id": "tv_chart"}
    html = f"""
<div class="tradingview-widget-container" style="height:{height}px;width:100%">
  <div id="tv_chart" style="height:{height}px;width:100%"></div>
  <script src="https://s3.tradingview.com/tv.js"></script>
  <script>new TradingView.widget({json.dumps(cfg)});</script>
</div>"""
    if hasattr(st, "iframe"):          # newer Streamlit; components.v1.html is deprecated there
        st.iframe(html, height=height + 10)
    else:
        components.html(html, height=height + 10)


def dark(fig, height, **kw):
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor=PANEL, plot_bgcolor=PANEL, **kw)
    return fig


@st.fragment(run_every=2)
def candle_chart():
    m = st.session_state.get("market")
    now = time.time()
    try:
        df = candles(int(now // 2))
    except requests.RequestException as e:
        st.warning(f"Coinbase candles unavailable: {e}")
        return
    x = pd.to_datetime(df["ts"], unit="s", utc=True).dt.tz_convert(TZ)
    fig = go.Figure(go.Candlestick(x=x, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
                                   increasing_line_color=UP, decreasing_line_color=DOWN, name="1-min"))
    if m:
        fig.add_vrect(x0=pd.Timestamp(m["open_ts"], unit="s", tz="UTC").tz_convert(TZ),
                      x1=pd.Timestamp(m["close_ts"], unit="s", tz="UTC").tz_convert(TZ),
                      fillcolor="rgba(232,163,61,0.08)", line_width=0, layer="below")
        fig.add_hline(y=m["floor_strike"], line_dash="dash", line_color=AMBER,
                      annotation_text=f"target {m['floor_strike']:,.2f}", annotation_position="top left")
    hist = [(t, p) for t, p in live_spot().history if t >= now - 3600]
    if hist:
        fig.add_trace(go.Scatter(x=pd.to_datetime([t for t, _ in hist], unit="s", utc=True).tz_convert(TZ),
                                 y=[p for _, p in hist], mode="lines", line=dict(color=BLUE, width=2),
                                 name="live (1 s)"))
        fig.add_hline(y=hist[-1][1], line_dash="dot", line_color=BLUE, line_width=1, opacity=0.6)
    dark(fig, 420, margin=dict(l=10, r=10, t=30, b=10), uirevision="candles", showlegend=False,
         xaxis_rangeslider_visible=False,
         title=dict(text="BTC-USD · Coinbase 1-min · current window shaded", font=dict(size=13, color=MUTED)))
    st.plotly_chart(fig, width="stretch", key="candles")


@st.fragment(run_every=2)
def prob_gauge():
    m = st.session_state.get("market")
    if not m:
        return
    _, spot = live_spot().price()
    choice = st.session_state.get("model", "baseline")
    p, src = model_probability(m, spot, choice)
    yb, ya = m.get("yes_bid"), m.get("yes_ask")
    mid = (yb + ya) / 2 if yb is not None and ya is not None else None
    color = UP if (p or 0) >= 0.5 else DOWN
    g = go.Figure(go.Indicator(
        mode="gauge+number", value=None if p is None else p * 100,
        number=dict(suffix="%", font=dict(color=color)),
        title=dict(text=f"P(UP) · {choice}" + (f"<br><span style='font-size:12px;color:{MUTED}'>"
                                                  f"white mark = market mid {mid * 100:.0f}%</span>" if mid else ""),
                   font=dict(size=14)),
        gauge=dict(axis=dict(range=[0, 100], ticksuffix="%"), bar=dict(color=color),
                   steps=[dict(range=[0, 50], color="rgba(229,83,75,0.15)"),
                          dict(range=[50, 100], color="rgba(34,179,94,0.15)")],
                   threshold=dict(line=dict(color="#f0f0f0", width=4), thickness=0.85,
                                  value=mid * 100 if mid is not None else 50))))
    dark(g, 330, margin=dict(l=25, r=25, t=70, b=10))
    st.plotly_chart(g, width="stretch", key="pgauge")
    st.caption(src)


@st.fragment(run_every=2)
def order_flow():
    m = st.session_state.get("market")
    now = time.time()
    if not m:
        return
    try:
        fetch_trades(min(m["open_ts"], now - 300))
    except requests.RequestException as e:
        st.warning(f"Coinbase trades unavailable: {e}")
    trades = sorted(st.session_state.get("trades", {}).values(), key=lambda t: t["id"])
    press = of.pressure(trades, now, 120)
    left, right = st.columns([1, 2.2])
    with left:
        color = UP if (press or 0) >= 0 else DOWN
        g = go.Figure(go.Indicator(
            mode="gauge+number", value=press, number=dict(valueformat="+.0f", font=dict(color=color)),
            title=dict(text=f"Order-flow pressure · 2 min<br><span style='font-size:12px;color:{MUTED}'>"
                            "−100 all aggressive selling · +100 all buying</span>", font=dict(size=14)),
            gauge=dict(axis=dict(range=[-100, 100]), bar=dict(color=color),
                       steps=[dict(range=[-100, 0], color="rgba(229,83,75,0.15)"),
                              dict(range=[0, 100], color="rgba(34,179,94,0.15)")])))
        dark(g, 270, margin=dict(l=25, r=25, t=70, b=5))
        st.plotly_chart(g, width="stretch", key="fgauge")
        rows = []
        for label, start in (("1 min", now - 60), ("5 min", now - 300), ("since open", m["open_ts"])):
            b, s = of.volumes(trades, start)
            rows.append({"window": label, "buy BTC": round(b, 3), "sell BTC": round(s, 3),
                         "buy %": f"{b / (b + s) * 100:.0f}%" if b + s else "--"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"Coinbase BTC-USD, aggressor side · {len(trades):,} trades held")
    with right:
        bk = of.buckets(trades, m["open_ts"], min(now, m["close_ts"]), 15)
        cv = of.cvd(trades, m["open_ts"])
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.08,
                            subplot_titles=("Aggressive buy vs sell per 15 s (BTC)",
                                            "Cumulative volume delta since window open (BTC)"))
        if bk:
            xs = pd.to_datetime([b[0] for b in bk], unit="s", utc=True).tz_convert(TZ)
            fig.add_trace(go.Bar(x=xs, y=[b[1] for b in bk], marker_color=UP, name="buy"), row=1, col=1)
            fig.add_trace(go.Bar(x=xs, y=[-b[2] for b in bk], marker_color=DOWN, name="sell"), row=1, col=1)
        if cv:
            fig.add_trace(go.Scatter(x=pd.to_datetime([c[0] for c in cv], unit="s", utc=True).tz_convert(TZ),
                                     y=[c[1] for c in cv], mode="lines", line=dict(color=BLUE, width=2),
                                     name="CVD"), row=2, col=1)
            fig.add_hline(y=0, line_color=MUTED, line_width=1, row=2, col=1)
        dark(fig, 420, barmode="relative", showlegend=False, margin=dict(l=10, r=10, t=40, b=10),
             uirevision="flow")
        fig.update_annotations(font=dict(size=12, color=MUTED))
        st.plotly_chart(fig, width="stretch", key="flowchart")


live_top()
left, right = st.columns([2.2, 1])
with left:
    tab_live, tab_tv = st.tabs(["Live chart (target line)", "TradingView"])
    with tab_live:
        candle_chart()
    with tab_tv:
        tradingview()   # not in a fragment: the widget streams its own data
with right:
    prob_gauge()
order_flow()

# ------------------------------------------------------------------ lower section (recorder database)
st.divider()
conn = db.connect()
with st.expander("Recent results", expanded=True):
    res = pd.read_sql("SELECT ticker, close_ts, result FROM results ORDER BY close_ts DESC LIMIT 48", conn)
    if res.empty:
        st.write("No settled windows yet. Start `python recorder.py`.")
    else:
        cells = "".join(
            f"<div title='{r.ticker}' style='width:26px;height:26px;margin:2px;border-radius:4px;"
            f"display:inline-block;text-align:center;line-height:26px;color:white;font-size:12px;"
            f"background:{UP if r.result == 'yes' else DOWN}'>"
            f"{'▲' if r.result == 'yes' else '▼'}</div>" for r in res.itertuples())
        st.markdown(f"<div style='max-width:420px'>{cells}</div>", unsafe_allow_html=True)
        st.caption(f"Newest first. Up rate in last {len(res)}: {(res['result'] == 'yes').mean():.0%}")

with st.expander("Recorder stats"):
    s = conn.execute("SELECT COUNT(*), MIN(ts), MAX(ts), AVG(feeds_ok) FROM snapshots").fetchone()
    n_res = conn.execute("SELECT COUNT(*) FROM results").fetchone()[0]
    if s[0]:
        c = st.columns(4)
        c[0].metric("Snapshots", f"{s[0]:,}")
        c[1].metric("Days recorded", f"{(s[2] - s[1]) / 86400:.1f}")
        c[2].metric("Settled windows", f"{n_res:,}")
        c[3].metric("Last snapshot", f"{time.time() - s[2]:.0f}s ago")
        st.caption(f"Average feed health {s[3]:.2f}/3."
                   + (" Under ~1,000 windows, model comparisons are mostly noise." if n_res < 1000 else ""))
    else:
        st.write("No snapshots yet. Start `python recorder.py`.")

with st.expander("Paper P&L"):
    pt = pd.read_sql("SELECT settled_ts, pnl FROM paper_trades WHERE pnl IS NOT NULL ORDER BY settled_ts", conn)
    if pt.empty:
        st.write("No settled paper trades yet. Run `python paper.py`.")
    else:
        fig = go.Figure(go.Scatter(x=pd.to_datetime(pt["settled_ts"], unit="s", utc=True).dt.tz_convert(TZ),
                                   y=pt["pnl"].cumsum(), mode="lines+markers", line=dict(color=BLUE, width=2)))
        fig.add_hline(y=0, line_color=MUTED, line_width=1)
        dark(fig, 320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="cumulative P&L ($)")
        st.plotly_chart(fig, width="stretch")
        st.write(f"{len(pt)} trades · total ${pt['pnl'].sum():+.2f} · win rate {(pt['pnl'] > 0).mean():.0%}")
    st.dataframe(pd.read_sql("SELECT datetime(ts,'unixepoch') AS time_utc, ticker, side, price, contracts, "
                             "ROUND(edge,3) AS edge, result, ROUND(pnl,2) AS pnl FROM paper_trades "
                             "ORDER BY ts DESC LIMIT 20", conn), hide_index=True, width="stretch")
conn.close()
st.caption("Research tool: paper signals only, nothing here places orders, not financial advice.")
