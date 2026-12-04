"""Funnel Model: live Streamlit dashboard for Kalshi KXBTC15M (15-minute BTC up/down).

    pip install -r requirements.txt
    streamlit run dashboard.py

PAPER SIGNALS ONLY. Nothing in this file (or this project) can place an order: Kalshi is read
through public GET endpoints without credentials.

Live parts refresh with st.fragment(run_every=...):
  * price, countdown and signal every 1 s (spot from Coinbase/Kraken/Bitstamp websockets,
    run in a background thread with the same feed code the recorder uses)
  * candles, probability gauge and order flow every 2 s
The lower section (results, recorder stats, paper P&L) reads the recorder's SQLite database.
"""
from __future__ import annotations

import asyncio
import collections
import math
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import json

import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from plotly.subplots import make_subplots

from btc15m import orderflow as of
from btc15m.config import Settings
from btc15m.features import baseline_prob, minute_features, robust_sigma
from btc15m.sources.exchanges import FeedManager, composite
from btc15m.sources.kalshi import parse_market, parse_orderbook, pick_active
from btc15m.strategy import decide

UP, DOWN, AMBER, BLUE, MUTED = "#0aac23", "#eb6263", "#fbb315", "#338ced", "#9c9c9c"
CB = "https://api.exchange.coinbase.com"
S = Settings.load()

st.set_page_config(page_title="Funnel Model · live", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container{padding-top:3rem;max-width:1500px}
.card{background:#191919;border:1px solid #2c2d31;border-radius:12px;padding:16px 18px;height:100%}
.card .k{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:#9c9c9c;margin-bottom:4px}
.card .big{font-size:44px;font-weight:800;line-height:1.05;font-variant-numeric:tabular-nums}
.card .mid{font-size:26px;font-weight:800}
.card .sub{color:#9c9c9c;font-size:14px;margin-top:4px}
.up{color:#0aac23}.down{color:#eb6263}.amber{color:#fbb315}.muted{color:#9c9c9c}
.tag{display:inline-block;border:1px solid #5a4615;color:#fbb315;border-radius:999px;padding:2px 10px;font-size:12px}
.grade{display:inline-block;background:#202124;border-radius:6px;padding:0 8px;font-weight:800;margin-left:6px}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ live spot (shared, 1 per server)
class LiveSpot:
    """Exchange websockets in a background thread; composite sampled every second."""

    def __init__(self, sources):
        self.fm = FeedManager(sources, S.feed_stale_after_s, S.rest_fallback_after_s,
                              S.reconnect_min_s, S.reconnect_max_s)
        self.history: collections.deque = collections.deque(maxlen=1500)   # (ts, price)
        self.mids: dict = {}
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        asyncio.run(self._main())

    async def _main(self):
        await self.fm.start()
        while True:
            now = time.time()
            mids = {f.name: f.q.mid for f in self.fm.feeds if f.q.mid is not None and f.healthy(now)}
            for f in self.fm.feeds:
                f.trades.clear()                     # not used here; keep memory flat
            self.mids = mids
            comp = composite(mids)
            if comp:
                self.history.append((now, comp["mean_mid"]))
            await asyncio.sleep(1 - (time.time() % 1))

    def price(self):
        return self.history[-1] if self.history else (None, None)

    def avg_since(self, t0):
        v = [p for t, p in self.history if t >= t0]
        return float(np.mean(v)) if v else None


@st.cache_resource
def live_spot() -> LiveSpot:
    return LiveSpot(S.sources)


@st.cache_resource
def http() -> httpx.Client:
    return httpx.Client(timeout=8, headers={"User-Agent": "btc15m-research/0.1"})


# ------------------------------------------------------------------ public data (cached briefly)
@st.cache_data(ttl=5, show_spinner=False)
def active_market(now_bucket: int) -> dict | None:
    now = time.time()
    r = http().get(f"{S.kalshi_base_url}/markets", params={
        "series_ticker": S.series_ticker, "min_close_ts": int(now), "max_close_ts": int(now) + 3600, "limit": 20})
    r.raise_for_status()
    m = pick_active(r.json().get("markets", []), now)
    return parse_market(m) if m else None


@st.cache_data(ttl=2, show_spinner=False)
def orderbook(ticker: str, now_bucket: int) -> dict:
    r = http().get(f"{S.kalshi_base_url}/markets/{ticker}/orderbook")
    r.raise_for_status()
    d = r.json()
    return parse_orderbook(d.get("orderbook_fp") or d.get("orderbook") or {})


@st.cache_data(ttl=2, show_spinner=False)
def candles(now_bucket: int) -> pd.DataFrame:
    r = http().get(f"{CB}/products/BTC-USD/candles", params={"granularity": 60})
    r.raise_for_status()
    df = pd.DataFrame(r.json(), columns=["ts", "low", "high", "open", "close", "volume"]).sort_values("ts")
    return df.tail(75).reset_index(drop=True)


def sigma_from_candles(df: pd.DataFrame) -> float | None:
    if len(df) < 6:
        return None
    mf = minute_features(df.set_index(df["ts"] + 60)[["close", "high", "low"]])
    v = robust_sigma(mf).dropna()
    return float(v.iloc[-1]) if len(v) else None


def _trades_page(after: str | None = None) -> tuple[list[dict], str | None, bool]:
    params = {"limit": 1000, **({"after": after} if after else {})}
    r = http().get(f"{CB}/products/BTC-USD/trades", params=params)
    if r.status_code == 429:            # public rate limit: try again on the next refresh
        return [], None, False
    r.raise_for_status()
    return of.parse_coinbase_trades(r.json()), r.headers.get("cb-after"), True


def fetch_trades(keep_since: float, pages_per_run: int = 6) -> None:
    """Accumulate Coinbase trades in session_state.

    Each refresh: newest pages until they overlap what we hold, then a few older pages from a
    saved cb-after cursor until history reaches `keep_since` (spread over refreshes so a page
    load never blocks for long).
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
        if "back_cursor" not in ss:
            ss["back_cursor"] = cursor
        if known is None or page[0]["id"] <= known or not cursor:
            break
        after = cursor
    for _ in range(pages_per_run):           # backward: fill history to keep_since
        cur = ss.get("back_cursor")
        if not cur or (store and min(t["ts"] for t in store.values()) <= keep_since):
            break
        page, cursor, ok = _trades_page(cur)
        if not ok or not page:
            break
        of.merge(store, page)
        ss["back_cursor"] = cursor
    of.merge(store, [], keep_since=keep_since)


# ------------------------------------------------------------------ database (recorder / predictor)
def db() -> sqlite3.Connection | None:
    try:
        c = sqlite3.connect(Path(S.db_path).resolve().as_uri() + "?mode=ro", uri=True, timeout=5)  # Windows-safe
        c.row_factory = sqlite3.Row
        c.execute("SELECT 1 FROM markets LIMIT 1")
        return c
    except sqlite3.Error:
        return None


def latest_prediction(ticker: str) -> dict | None:
    c = db()
    if not c:
        return None
    try:
        r = c.execute("SELECT * FROM predictions WHERE ticker=? ORDER BY ts DESC LIMIT 1", (ticker,)).fetchone()
        return dict(r) if r and time.time() - r["ts"] < 20 else None
    except sqlite3.Error:
        return None
    finally:
        c.close()


# ------------------------------------------------------------------ helpers
def fmt_usd(v, d=2):
    return "--" if v is None else f"${v:,.{d}f}"


def clock(secs):
    s = max(0, int(secs))
    return f"{s // 60:02d}:{s % 60:02d}"


def card(label, body, sub=""):
    st.markdown(f'<div class="card"><div class="k">{label}</div>{body}'
                f'{f"<div class=sub>{sub}</div>" if sub else ""}</div>', unsafe_allow_html=True)


def model_probability(m: dict, spot: float, choice: str) -> tuple[float | None, str]:
    """P(UP) from the chosen model. Baseline is recomputed live; lr/gbm come from the predictor."""
    now = time.time()
    secs_left = m["close_ts"] - now
    if choice == "baseline":
        sig = sigma_from_candles(candles(int(now // 2)))
        if sig is None or spot is None:
            return None, "baseline: not enough candles yet"
        obs = live_spot().avg_since(m["close_ts"] - 60) if secs_left < 60 else None
        p, _ = baseline_prob([spot], [m["floor_strike"]], [secs_left], [sig],
                             [obs if obs is not None else np.nan])
        return float(p[0]), f"baseline, live (σ {sig * math.sqrt(60) * 100:.3f}%/min)"
    pred = latest_prediction(m["ticker"])
    col = {"lr": "p_lr", "gbm": "p_lgbm"}[choice]
    if not pred or pred.get(col) is None:
        return None, f"{choice}: needs `btc15m predict` running with a trained model"
    return float(pred[col]), f"{choice} (predictor, {time.time() - pred['ts']:.0f}s ago)"


# ------------------------------------------------------------------ page
st.markdown('<span style="font-size:24px;font-weight:800">Funnel Model</span> &nbsp;'
            '<span class="tag">Paper signals only · no orders</span>', unsafe_allow_html=True)

with st.sidebar:
    st.header("Settings")
    st.radio("Model", ["baseline", "lr", "gbm"], key="model", horizontal=True,
             help="baseline: Brownian model recomputed live from spot and 1-min volatility. "
                  "lr / gbm: logistic regression / LightGBM from the running predictor.")
    st.slider("Edge threshold (¢ per contract, after fee)", 1, 10, 3, key="thr_c")
    st.caption("Signal = model probability − ask − Kalshi taker fee > threshold. "
               "Grade A if edge ≥ 2× threshold, else B. Order flow is context only.")
    st.caption("Over 90 days of out-of-sample data no model beat the Kalshi price after fees, "
               "so expect NO EDGE most of the time.")

live_spot()  # start feeds on first load


@st.fragment(run_every=1)
def live_top():
    now = time.time()
    try:
        m = active_market(int(now // 5))
    except httpx.HTTPError as e:
        st.error(f"Kalshi unreachable: {e}")
        return
    if m is None or m["close_ts"] <= now:
        active_market.clear()
        st.info("No open KXBTC15M window right now (between windows or Kalshi maintenance).")
        return
    st.session_state["market"] = m
    ts, spot = live_spot().price()
    n_up = len(live_spot().mids)
    strike, secs_left = m["floor_strike"], m["close_ts"] - now
    try:
        ob = orderbook(m["ticker"], int(now // 2))
    except httpx.HTTPError:
        ob = {}
    c1, c2, c3 = st.columns([1.25, 1, 1.35])
    with c1:
        if spot is None:
            card("BTC live · 3 exchanges", '<div class="big muted">connecting…</div>')
        else:
            d = spot - strike
            cls = "up" if d >= 0 else "down"
            card(f"BTC live · {n_up}/{len(S.sources)} exchanges",
                 f'<div class="big {cls}">{fmt_usd(spot)}</div>',
                 f'<span class="{cls}">{"▲" if d >= 0 else "▼"} {"+" if d >= 0 else "−"}{fmt_usd(abs(d))} '
                 f'({d / strike * 100:+.3f}%)</span> vs target {fmt_usd(strike)}')
    with c2:
        warn = "amber" if secs_left <= 60 else ""
        yb, ya = ob.get("yes_bid"), ob.get("yes_ask")
        q = f"YES {yb * 100:.1f} / {ya * 100:.1f}¢" if yb is not None and ya is not None else "no quote"
        card("Window closes in", f'<div class="big {warn}">{clock(secs_left)}</div>',
             f'{m["ticker"].split("-", 1)[1]} · close '
             f'{datetime.fromtimestamp(m["close_ts"], timezone.utc):%H:%M} UTC · {q}')
    with c3:
        p, src = model_probability(m, spot, st.session_state.get("model", "baseline"))
        thr = st.session_state.get("thr_c", 3) / 100
        sig = decide(p, ob.get("yes_ask"), ob.get("no_ask"), thr, fee_coef=S.taker_fee_coef)
        trades = list(st.session_state.get("trades", {}).values())
        ctx = of.flow_context(sig["side"], of.pressure(trades, now, 120))
        if sig["side"]:
            cls = "up" if sig["side"] == "YES" else "down"
            body = (f'<div class="mid {cls}">{sig["action"]}<span class="grade">{sig["grade"]}</span></div>')
            sub = f'edge {sig["edge"] * 100:+.1f}¢ / contract after fee · flow {ctx}'
        else:
            body = '<div class="mid amber">NO EDGE</div>'
            e = sig["edge"]
            sub = ("no model probability" if p is None else
                   f'best edge {e * 100:+.1f}¢ (need > {thr * 100:.0f}¢)' if e is not None else "no quote")
        card("Paper signal only", body, f'{sub}<br><span class="muted">{src}</span>')


def tv_study(name: str) -> str:
    """'RSI' -> 'RSI@tv-basicstudies'; full TradingView study ids are passed through."""
    return name if ("@" in name or ";" in name) else f"{name}@tv-basicstudies"


def tradingview(height: int = 600) -> None:
    cfg = {"autosize": True, "symbol": S.tv_symbol, "interval": S.tv_interval, "timezone": S.tv_timezone,
           "theme": "dark", "style": "1", "locale": "en", "allow_symbol_change": True,
           "studies": [tv_study(x) for x in S.tv_studies], "container_id": "tv_chart"}
    components.html(f"""
<div class="tradingview-widget-container" style="height:{height}px;width:100%">
  <div id="tv_chart" style="height:{height}px;width:100%"></div>
  <script src="https://s3.tradingview.com/tv.js"></script>
  <script>new TradingView.widget({json.dumps(cfg)});</script>
</div>""", height=height + 10)


@st.fragment(run_every=2)
def candle_chart():
    m = st.session_state.get("market")
    now = time.time()
    if True:
        try:
            df = candles(int(now // 2))
        except httpx.HTTPError as e:
            st.warning(f"Coinbase candles unavailable: {e}")
            return
        x = pd.to_datetime(df["ts"], unit="s", utc=True)
        fig = go.Figure(go.Candlestick(x=x, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
                                       increasing_line_color=UP, decreasing_line_color=DOWN, name="1-min"))
        if m:
            fig.add_vrect(x0=pd.to_datetime(m["open_ts"], unit="s", utc=True),
                          x1=pd.to_datetime(m["close_ts"], unit="s", utc=True),
                          fillcolor="rgba(251,179,21,0.08)", line_width=0, layer="below")
            fig.add_hline(y=m["floor_strike"], line_dash="dash", line_color=MUTED,
                          annotation_text=f"target {m['floor_strike']:,.2f}", annotation_position="top left")
        hist = [(t, p) for t, p in live_spot().history if t >= now - 3600]
        if hist:
            fig.add_trace(go.Scatter(x=pd.to_datetime([t for t, _ in hist], unit="s", utc=True), y=[p for _, p in hist],
                                     mode="lines", line=dict(color=BLUE, width=2), name="live (1 s)"))
            fig.add_hline(y=hist[-1][1], line_dash="dot", line_color=BLUE, line_width=1, opacity=0.6)
        fig.update_layout(template="plotly_dark", height=420, margin=dict(l=10, r=10, t=30, b=10),
                          paper_bgcolor="#191919", plot_bgcolor="#191919", uirevision="candles",
                          xaxis_rangeslider_visible=False, showlegend=False,
                          title=dict(text="BTC-USD · Coinbase 1-min · window shaded", font=dict(size=13, color=MUTED)))
        st.plotly_chart(fig, width="stretch", key="candles")


@st.fragment(run_every=2)
def prob_gauge():
    m = st.session_state.get("market")
    now = time.time()
    if True:
        if not m:
            return
        ts, spot = live_spot().price()
        choice = st.session_state.get("model", "baseline")
        p, src = model_probability(m, spot, choice)
        try:
            ob = orderbook(m["ticker"], int(now // 2))
            mid = (ob["yes_bid"] + ob["yes_ask"]) / 2 if ob.get("yes_bid") is not None and ob.get("yes_ask") else None
        except (httpx.HTTPError, KeyError):
            mid = None
        g = go.Figure(go.Indicator(
            mode="gauge+number", value=None if p is None else p * 100,
            number=dict(suffix="%", font=dict(color=UP if (p or 0) >= 0.5 else DOWN)),
            title=dict(text=f"P(UP) · {choice}" + (f"<br><span style='font-size:12px;color:{MUTED}'>"
                                                      f"white mark = market mid {mid * 100:.0f}%</span>" if mid else ""),
                       font=dict(size=14)),
            gauge=dict(axis=dict(range=[0, 100], ticksuffix="%"), bar=dict(color=UP if (p or 0) >= 0.5 else DOWN),
                       steps=[dict(range=[0, 50], color="rgba(235,98,99,0.15)"),
                              dict(range=[50, 100], color="rgba(10,172,35,0.15)")],
                       threshold=dict(line=dict(color="#efefef", width=4), thickness=0.85,
                                      value=mid * 100 if mid is not None else 50))))
        g.update_layout(template="plotly_dark", height=330, margin=dict(l=25, r=25, t=70, b=10),
                        paper_bgcolor="#191919")
        st.plotly_chart(g, width="stretch", key="pgauge")
        st.caption(src if p is not None else src)


@st.fragment(run_every=2)
def order_flow():
    m = st.session_state.get("market")
    now = time.time()
    if not m:
        return
    keep_since = min(m["open_ts"], now - 300)
    try:
        fetch_trades(keep_since)
    except httpx.HTTPError as e:
        st.warning(f"Coinbase trades unavailable: {e}")
    trades = sorted(st.session_state.get("trades", {}).values(), key=lambda t: t["id"])
    press = of.pressure(trades, now, 120)
    left, right = st.columns([1, 2.2])
    with left:
        g = go.Figure(go.Indicator(
            mode="gauge+number", value=press,
            number=dict(valueformat="+.0f", font=dict(color=UP if (press or 0) >= 0 else DOWN)),
            title=dict(text="Order-flow pressure · 2 min<br><span style='font-size:12px;color:#9c9c9c'>"
                            "−100 all aggressive selling · +100 all buying</span>", font=dict(size=14)),
            gauge=dict(axis=dict(range=[-100, 100]), bar=dict(color=UP if (press or 0) >= 0 else DOWN),
                       steps=[dict(range=[-100, 0], color="rgba(235,98,99,0.15)"),
                              dict(range=[0, 100], color="rgba(10,172,35,0.15)")])))
        g.update_layout(template="plotly_dark", height=270, margin=dict(l=25, r=25, t=70, b=5), paper_bgcolor="#191919")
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
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.06,
                            subplot_titles=("Aggressive buy vs sell per 15 s (BTC)", "Cumulative volume delta since open (BTC)"))
        if bk:
            xs = pd.to_datetime([b[0] for b in bk], unit="s", utc=True)
            fig.add_trace(go.Bar(x=xs, y=[b[1] for b in bk], marker_color=UP, name="buy"), row=1, col=1)
            fig.add_trace(go.Bar(x=xs, y=[-b[2] for b in bk], marker_color=DOWN, name="sell"), row=1, col=1)
        if cv:
            fig.add_trace(go.Scatter(x=pd.to_datetime([c[0] for c in cv], unit="s", utc=True), y=[c[1] for c in cv],
                                     mode="lines", line=dict(color=BLUE, width=2), name="CVD"), row=2, col=1)
            fig.add_hline(y=0, line_color=MUTED, line_width=1, row=2, col=1)
        fig.update_layout(template="plotly_dark", height=420, barmode="relative", showlegend=False,
                          margin=dict(l=10, r=10, t=40, b=10), paper_bgcolor="#191919", plot_bgcolor="#191919",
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
        tradingview()   # not in a fragment: the widget streams its own data, no reloads
with right:
    prob_gauge()
order_flow()

# ------------------------------------------------------------------ lower section
st.divider()
conn = db()
if conn is None:
    st.info(f"No recorder database at {S.db_path}. Run `btc15m record` (and `btc15m predict`) "
            "to fill the results, stats and paper P&L below.")
else:
    with st.expander("Recent results", expanded=True):
        rows = conn.execute(
            "SELECT m.ticker, m.close_ts, m.floor_strike, m.expiration_value, m.result, "
            "(SELECT p_champion FROM predictions p WHERE p.ticker=m.ticker AND p.secs_left > 60 "
            " ORDER BY ts DESC LIMIT 1) p_up FROM markets m WHERE m.result IS NOT NULL "
            "ORDER BY m.close_ts DESC LIMIT 16").fetchall()
        res = pd.DataFrame([{
            "closed (UTC)": datetime.fromtimestamp(r["close_ts"], timezone.utc).strftime("%H:%M"),
            "target": r["floor_strike"], "settled": r["expiration_value"],
            "result": "▲ UP" if r["result"] == "yes" else "▼ DOWN",
            "our call (1 min before)": "--" if r["p_up"] is None else
            f'{"▲ UP" if r["p_up"] >= 0.5 else "▼ DOWN"} {max(r["p_up"], 1 - r["p_up"]) * 100:.0f}%',
            "right?": "" if r["p_up"] is None else ("✓" if (r["p_up"] >= 0.5) == (r["result"] == "yes") else "✗"),
        } for r in rows])
        st.dataframe(res, hide_index=True, width="stretch")
    with st.expander("Recorder stats"):
        now = time.time()
        q = lambda sql, *a: conn.execute(sql, a).fetchone()[0]
        last = q("SELECT MAX(ts) FROM market_snapshots")
        c = st.columns(4)
        c[0].metric("Last Kalshi snapshot", "--" if last is None else f"{now - last:.0f}s ago")
        c[1].metric("Snapshots · last hour", f'{q("SELECT COUNT(*) FROM market_snapshots WHERE ts > ?", now - 3600):,}')
        c[2].metric("Spot seconds · last hour", f'{q("SELECT COUNT(*) FROM composite WHERE ts > ?", now - 3600):,}')
        c[3].metric("Settled windows", f'{q("SELECT COUNT(*) FROM markets WHERE result IS NOT NULL"):,}')
        mae = conn.execute("SELECT AVG(ABS(proxy_settle-expiration_value)) FROM markets WHERE proxy_n >= 55 "
                           "AND expiration_value IS NOT NULL").fetchone()[0]
        st.caption(f"Settlement proxy vs official BRTI: mean abs error {fmt_usd(mae)}" if mae else
                   "Settlement proxy accuracy: not enough live windows yet.")
    with st.expander("Paper P&L"):
        try:
            pt = pd.read_sql("SELECT strategy, settled_ts, pnl FROM paper_trades WHERE pnl IS NOT NULL "
                             "ORDER BY settled_ts", conn)
        except Exception:  # noqa: BLE001 - table appears once the predictor has run
            pt = pd.DataFrame()
        if pt.empty:
            st.caption("No settled paper trades yet.")
        else:
            fig = go.Figure()
            for name, g in pt.groupby("strategy"):
                fig.add_trace(go.Scatter(x=pd.to_datetime(g["settled_ts"], unit="s", utc=True), y=g["pnl"].cumsum(),
                                         mode="lines+markers", name=name, line=dict(width=2)))
            fig.add_hline(y=0, line_color=MUTED, line_width=1)
            fig.update_layout(template="plotly_dark", height=340, margin=dict(l=10, r=10, t=10, b=10),
                              paper_bgcolor="#191919", plot_bgcolor="#191919", yaxis_title="cumulative P&L ($)")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(pt.groupby("strategy")["pnl"].agg(trades="count", pnl="sum").reset_index(),
                         hide_index=True, width="stretch")
    conn.close()
st.caption("Research tool: paper signals only, nothing here places orders, not financial advice.")
