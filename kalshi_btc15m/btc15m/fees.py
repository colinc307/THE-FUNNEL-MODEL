"""Kalshi trading fees.

Series KXBTC15M reports fee_type 'quadratic', multiplier 1, no maker fees. Kalshi's
published taker formula (fee schedule / CFTC filing):

    fee = round_up( 0.07 * C * P * (1 - P) )      C = contracts, P = price in dollars

Rounding: historically up to the next cent per order. Current docs: the trade fee is
rounded up to $0.000001, then the balance is aligned to $0.0001 (direct members) or $0.01.
`rounding` selects which to model; 'cent' is the conservative default.
"""
from __future__ import annotations

import math


def taker_fee(price: float, contracts: float = 1.0, coef: float = 0.07, rounding: str = "cent") -> float:
    """Total fee in dollars for one order of `contracts` at `price`."""
    raw = coef * contracts * price * (1 - price)
    if rounding == "cent":
        return math.ceil(raw * 100 - 1e-9) / 100
    if rounding == "bp":  # $0.0001 grid (direct members)
        return math.ceil(raw * 1e4 - 1e-9) / 1e4
    return raw


def fee_per_contract(price: float, contracts: float = 100, coef: float = 0.07, rounding: str = "cent") -> float:
    return taker_fee(price, contracts, coef, rounding) / contracts


def edge_after_fee(p_win: float, ask: float | None, contracts: float = 100, coef: float = 0.07,
                   rounding: str = "cent") -> float | None:
    """Expected profit per contract of buying at `ask` if the true win probability is p_win."""
    if ask is None or not (0 < ask < 1) or p_win is None or p_win != p_win:
        return None
    return p_win - ask - fee_per_contract(ask, contracts, coef, rounding)
