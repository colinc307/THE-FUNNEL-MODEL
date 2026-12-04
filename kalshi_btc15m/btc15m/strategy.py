"""Threshold strategy used by the Streamlit dashboard (paper signal only; never places orders).

Edge of buying a side = model probability of that side - ask - Kalshi taker fee per contract.
Signal when the better side's edge exceeds `threshold`; grade A if edge >= 2 x threshold, else B.
"""
from __future__ import annotations

from .fees import edge_after_fee


def decide(p_up: float | None, yes_ask: float | None, no_ask: float | None, threshold: float = 0.03,
           contracts: float = 100, fee_coef: float = 0.07) -> dict:
    ey = edge_after_fee(p_up, yes_ask, contracts, fee_coef) if p_up is not None else None
    en = edge_after_fee(1 - p_up, no_ask, contracts, fee_coef) if p_up is not None else None
    best = max(((s, e) for s, e in (("YES", ey), ("NO", en)) if e is not None), key=lambda x: x[1], default=None)
    out = {"edge_yes": ey, "edge_no": en, "threshold": threshold}
    if best is None or best[1] <= threshold:
        return {**out, "action": "NO EDGE", "side": None, "edge": best[1] if best else None, "grade": None}
    side, edge = best
    return {**out, "action": "UP · BUY YES" if side == "YES" else "DOWN · BUY NO", "side": side, "edge": edge,
            "grade": "A" if edge >= 2 * threshold else "B"}
