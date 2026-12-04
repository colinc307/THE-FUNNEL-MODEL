"""Phase 4: Streamlit dashboard.   Run:  streamlit run dashboard.py"""
import os
import time

import pandas as pd
import streamlit as st

import config
import db
from paper import latest_prediction

st.set_page_config(page_title="KXBTC15M research", layout="wide")
REFRESH = st.sidebar.slider("Refresh every (s)", 2, 30, 5)
MODEL = st.sidebar.selectbox("Model", ["baseline", "lr", "gbm"],
                             index=["baseline", "lr", "gbm"].index(config.PAPER_MODEL))
st.title("Kalshi BTC 15-minute up/down — research dashboard")
st.caption("Paper trading only. Nothing here places orders.")

conn = db.connect()
try:
    row = latest_prediction(conn, MODEL)
except SystemExit as e:
    st.warning(str(e))
    row = latest_prediction(conn, "baseline")

if row is None or pd.isna(row.get("ticker")):
    st.info("No recent snapshots. Start `python recorder.py`.")
else:
    age = time.time() - row["ts"]
    left = max(int(row["secs_left"] - age), 0)
    c = st.columns(5)
    c[0].metric("BTC (composite)", f"${row['spot_composite']:,.2f}",
                f"{row['dist_usd']:+,.2f} vs target")
    c[1].metric("Target", f"${row['floor_strike']:,.2f}")
    c[2].metric("Countdown", f"{left // 60:02d}:{left % 60:02d}")
    c[3].metric("Market P(up) (mid)", f"{row['mid']:.1%}",
                f"bid {row['yes_bid']:.2f} / ask {row['yes_ask']:.2f}", delta_color="off")
    c[4].metric(f"Model P(up) ({MODEL})", f"{row['model_prob']:.1%}",
                f"{row['model_prob'] - row['mid']:+.1%} vs market")
    st.caption(f"{row['ticker']} · data {age:.0f}s old · {int(row['feeds_ok'])}/3 feeds")

    hist = pd.read_sql("SELECT ts, spot_composite, floor_strike FROM snapshots WHERE ticker=? "
                       "ORDER BY ts", conn, params=(row["ticker"],))
    hist["time"] = pd.to_datetime(hist["ts"], unit="s", utc=True).dt.tz_convert(config.TIMEZONE)
    st.subheader("BTC vs target (this window)")
    st.line_chart(hist.set_index("time")[["spot_composite", "floor_strike"]]
                  .rename(columns={"spot_composite": "BTC", "floor_strike": "Target"}))

left_col, right_col = st.columns(2)
with left_col:
    st.subheader("Recent results")
    res = pd.read_sql("SELECT ticker, close_ts, result FROM results ORDER BY close_ts DESC LIMIT 48",
                      conn)
    if res.empty:
        st.write("No settled windows yet.")
    else:
        cells = "".join(
            f"<div title='{r.ticker}' style='width:26px;height:26px;margin:2px;border-radius:4px;"
            f"display:inline-block;text-align:center;line-height:26px;color:white;font-size:12px;"
            f"background:{'#2e9e5b' if r.result == 'yes' else '#d1495b'}'>"
            f"{'▲' if r.result == 'yes' else '▼'}</div>" for r in res.itertuples())
        st.markdown(f"<div style='max-width:380px'>{cells}</div>", unsafe_allow_html=True)
        st.caption(f"Newest first. Up rate in last {len(res)}: {(res['result'] == 'yes').mean():.0%}")

    st.subheader("Recorder stats")
    s = conn.execute("SELECT COUNT(*), MIN(ts), MAX(ts), AVG(feeds_ok) FROM snapshots").fetchone()
    n_res = conn.execute("SELECT COUNT(*) FROM results").fetchone()[0]
    if s[0]:
        days = (s[2] - s[1]) / 86400
        st.write(f"**{s[0]:,}** snapshots over **{days:.1f}** days · **{n_res}** settled windows · "
                 f"avg feed health {s[3]:.2f}/3")
        if n_res < 1000:
            st.caption("Under ~1,000 windows, model comparisons are mostly noise.")

with right_col:
    st.subheader("Paper P&L")
    pt = pd.read_sql("SELECT settled_ts, pnl FROM paper_trades WHERE pnl IS NOT NULL "
                     "ORDER BY settled_ts", conn)
    if pt.empty:
        st.write("No settled paper trades yet. Run `python paper.py`.")
    else:
        pt["time"] = pd.to_datetime(pt["settled_ts"], unit="s", utc=True).dt.tz_convert(config.TIMEZONE)
        pt["cumulative"] = pt["pnl"].cumsum()
        st.line_chart(pt.set_index("time")["cumulative"])
        st.write(f"{len(pt)} trades · total ${pt['pnl'].sum():+.2f} · "
                 f"win rate {(pt['pnl'] > 0).mean():.0%}")
    st.dataframe(pd.read_sql("SELECT datetime(ts,'unixepoch') AS time_utc, ticker, side, price, "
                             "contracts, ROUND(edge,3) AS edge, result, ROUND(pnl,2) AS pnl "
                             "FROM paper_trades ORDER BY ts DESC LIMIT 20", conn),
                 hide_index=True)

if not os.getenv("DASHBOARD_NO_REFRESH"):  # set in tests to render once
    time.sleep(REFRESH)
    st.rerun()
