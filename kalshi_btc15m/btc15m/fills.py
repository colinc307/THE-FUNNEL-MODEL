"""Realistic paper fills from the recorded Kalshi book (simulation only; nothing is sent).

Kalshi's book holds bids only: YES bids and NO bids. Buying YES lifts NO bids (a NO bid at p is a
YES offer at 1 - p); selling YES hits YES bids. A taker order walks levels until it is filled, and
pays `slippage` per contract on top for the quote moving between our snapshot and the fill.

Maker (resting) orders pay no fee but only fill when the market actually trades through them:
  * a later print at a better price for the other side (from public Kalshi trades), after the
    queue that was ahead of us at that price has traded, or
  * the opposite best price crossing our level (the book moved through us).
Being filled is itself bad news (adverse selection): that is exactly what this tries to capture.
"""
from __future__ import annotations

import json


def levels(book_json: str | dict | None) -> dict:
    if not book_json:
        return {"yes": [], "no": []}
    b = json.loads(book_json) if isinstance(book_json, str) else book_json
    f = lambda lv: sorted(((float(p), float(s)) for p, s in lv or [] if float(s) > 0), key=lambda x: -x[0])
    return {"yes": f(b.get("yes")), "no": f(b.get("no"))}


def offers(book: dict, side: str) -> list[tuple[float, float]]:
    """Asks for buying `side` (cheapest first)."""
    other = book["no" if side == "YES" else "yes"]
    return [(round(1 - p, 4), s) for p, s in other]


def bids(book: dict, side: str) -> list[tuple[float, float]]:
    """Bids for selling `side` (best first)."""
    return book["yes" if side == "YES" else "no"]


def walk(levels_: list[tuple[float, float]], qty: float, limit: float | None = None,
         buying: bool = True) -> tuple[float | None, float]:
    """Average price and quantity filled walking `levels_` (best first), not past `limit`."""
    got, cost = 0.0, 0.0
    for px, sz in levels_:
        if limit is not None and ((buying and px > limit + 1e-9) or (not buying and px < limit - 1e-9)):
            break
        take = min(sz, qty - got)
        got += take
        cost += take * px
        if got >= qty - 1e-9:
            break
    return (cost / got if got else None), got


def taker_buy(book_json, side: str, qty: float, limit: float | None, slippage: float = 0.0):
    """(avg price incl. slippage, filled qty) for a market buy of `side` capped at `limit`."""
    avg, got = walk(offers(levels(book_json), side), qty, limit, buying=True)
    return (None, 0.0) if avg is None else (min(round(avg + slippage, 4), 0.99), got)


def taker_sell(book_json, side: str, qty: float, slippage: float = 0.0):
    """(avg price after slippage, qty). Anything the book cannot absorb sells 1c under its last level."""
    lv = bids(levels(book_json), side)
    avg, got = walk(lv, qty, None, buying=False)
    if got < qty:
        last = (lv[-1][0] if lv else 0.01) - 0.01
        avg = ((avg or 0) * got + max(last, 0.0) * (qty - got)) / qty
    return max(round(avg - slippage, 4), 0.0), qty


def queue_at(book_json, side: str, price: float) -> float:
    """Contracts already resting on `side` at `price` (ahead of a new order there)."""
    return sum(s for p, s in bids(levels(book_json), side) if abs(p - price) < 1e-6)


def maker_filled(side: str, price: float, qty: float, queue_ahead: float, trades: list[tuple],
                 best_ask_now: float | None) -> bool:
    """Has a resting BUY of `side` at `price` filled?

    trades: (yes_price, count, taker_side) printed after the order was placed. A taker selling our
    side hits bids: for YES that is taker_side 'no' at yes_price <= price; for NO it is taker_side
    'yes' at no price (1 - yes_price) <= price. Prints strictly better than our price fill us
    at once (they must have gone through our level); prints at our price fill us after the queue.
    """
    if best_ask_now is not None and best_ask_now <= price - 0.01 + 1e-9:
        return True           # the offer side moved through our bid
    at_level = 0.0
    for yp, cnt, taker in trades:
        if yp is None or cnt is None:
            continue
        p_side = yp if side == "YES" else 1 - yp
        hits_us = taker == ("no" if side == "YES" else "yes")
        if not hits_us:
            continue
        if p_side < price - 1e-6:
            return True
        if abs(p_side - price) < 1e-6:
            at_level += cnt
    return at_level >= queue_ahead + qty
