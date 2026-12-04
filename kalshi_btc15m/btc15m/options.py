"""Options Desk: BTC options context from Deribit's public (no-auth, read-only) API.

Shows what the options market expects for volatility, and converts it to the 15-minute
move it implies, next to our own realised estimate. Cached for 60 s.
"""
from __future__ import annotations

import math
import time

import httpx

BASE = "https://www.deribit.com/api/v2/public"
_cache: dict = {"ts": 0.0, "data": None}


def _get(c: httpx.Client, path: str, **params):
    r = c.get(f"{BASE}/{path}", params=params, timeout=10)
    r.raise_for_status()
    return r.json()["result"]


def snapshot() -> dict:
    now = time.time()
    if _cache["data"] is not None and now - _cache["ts"] < 60:
        return _cache["data"]
    try:
        with httpx.Client() as c:
            idx = _get(c, "get_index_price", index_name="btc_usd")["index_price"]
            dv = _get(c, "get_volatility_index_data", currency="BTC", resolution="60",
                      start_timestamp=int((now - 3 * 3600) * 1000), end_timestamp=int(now * 1000))
            dvol = dv["data"][-1][4] if dv.get("data") else None
            book = _get(c, "get_book_summary_by_currency", currency="BTC", kind="option")
    except Exception as e:  # noqa: BLE001 - shown on the page, never fatal
        data = {"ok": False, "error": f"Deribit unavailable: {type(e).__name__}"}
        _cache.update(ts=now, data=data)
        return data
    # nearest expiry ATM implied vol, and put/call open interest
    by_exp: dict[str, list] = {}
    for o in book:
        parts = o["instrument_name"].split("-")   # BTC-27DEC26-100000-C
        if len(parts) == 4:
            by_exp.setdefault(parts[1], []).append((float(parts[2]), parts[3], o))
    expiries = sorted(by_exp, key=lambda e: time.mktime(time.strptime(e, "%d%b%y")))
    atm = None
    for e in expiries:
        opts = [x for x in by_exp[e] if x[2].get("mark_iv")]
        if not opts:
            continue
        k, _, o = min(opts, key=lambda x: abs(x[0] - idx))
        atm = {"expiry": e, "strike": k, "iv": o["mark_iv"]}
        break
    oi_c = sum(o.get("open_interest") or 0 for o in book if o["instrument_name"].endswith("-C"))
    oi_p = sum(o.get("open_interest") or 0 for o in book if o["instrument_name"].endswith("-P"))
    vol_c = sum(o.get("volume") or 0 for o in book if o["instrument_name"].endswith("-C"))
    vol_p = sum(o.get("volume") or 0 for o in book if o["instrument_name"].endswith("-P"))
    move15 = None
    if dvol:
        # annualised % -> 1-sd move over 15 minutes
        move15 = idx * dvol / 100 * math.sqrt(15 / (365 * 24 * 60))
    data = {
        "ok": True, "ts": now, "index": idx, "dvol": dvol, "atm": atm,
        "implied_15m_move": move15,
        "put_call_oi": (oi_p / oi_c) if oi_c else None,
        "put_call_volume": (vol_p / vol_c) if vol_c else None,
    }
    _cache.update(ts=now, data=data)
    return data
