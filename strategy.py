"""Entry rule shared by backtest.py and paper.py.

Buy YES if  p - yes_ask - fee_per_contract(yes_ask) > threshold
Buy NO  if  (1-p) - no_ask - fee_per_contract(no_ask) > threshold
Paying the ask means the spread is already in the cost; fees are Kalshi's taker formula.
"""
import math

import config
from fees import fee_per_contract


def _valid(price):
    return price is not None and not (isinstance(price, float) and math.isnan(price)) \
        and 0.0 < price < 1.0


def edges(p, yes_ask, no_ask, contracts=None):
    out = {}
    if _valid(yes_ask):
        out["yes"] = p - yes_ask - fee_per_contract(yes_ask, contracts)
    if _valid(no_ask):
        out["no"] = (1.0 - p) - no_ask - fee_per_contract(no_ask, contracts)
    return out


def decide(p, yes_ask, no_ask, secs_left, threshold=None, contracts=None):
    """Returns (side, price, edge) or None."""
    threshold = config.EDGE_THRESHOLD if threshold is None else threshold
    if p is None or secs_left is None or secs_left < config.MIN_SECONDS_LEFT:
        return None
    e = edges(p, yes_ask, no_ask, contracts)
    if not e:
        return None
    side = max(e, key=e.get)
    if e[side] <= threshold:
        return None
    return side, (yes_ask if side == "yes" else no_ask), e[side]
