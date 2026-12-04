"""Live BUY / WAIT signal (advisory only; nothing here can place an order).

"confidence" checks: BUY the side we predict only when our confidence in that direction is
high (>= 75%, grade A, every estimate agrees, data fresh, price not too high, stable).
Default ("edge" mode): additionally requires a model that beats the market out-of-sample and a
positive edge after fees. BTC15M_SIGNAL_MODE=confidence drops those two checks.
The rule is strict: the answer is WAITING unless *every* gating check passes. A check that cannot be
evaluated (missing data) counts as failed. The first failed check is the reason shown.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import Settings


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    gate: bool = True          # False: shown for information, does not block a BUY

    def as_dict(self) -> dict:
        return {"name": self.name, "ok": self.ok, "detail": self.detail, "gate": self.gate}


def _ok(v) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def evaluate(pred: dict, s: Settings, champion: str, n_total_feeds: int,
             recent_sides: list[str | None] | None = None) -> dict:
    """pred: a predictions row (dict). recent_sides: signal-side candidates of the previous
    snapshots in the same window, newest last ("YES"/"NO"/None)."""
    p = pred.get("p_champion")
    side = None if not _ok(p) else ("YES" if p >= 0.5 else "NO")
    p_side = None if side is None else (p if side == "YES" else 1 - p)
    ask = pred.get("yes_ask") if side == "YES" else pred.get("no_ask") if side == "NO" else None
    edge = pred.get("edge_yes") if side == "YES" else pred.get("edge_no") if side == "NO" else None
    checks: list[Check] = []
    edge_mode = s.signal_mode == "edge"

    proven = champion not in (None, "market")
    checks.append(Check("Proven edge", proven or not s.signal_require_proven_edge,
                        f"champion model: {champion}" if proven else
                        "no model has beaten the Kalshi price after fees yet", gate=edge_mode))
    ya, na = pred.get("yes_ask"), pred.get("no_ask")
    spread = (ya + na - 1) if _ok(ya) and _ok(na) else None
    nf = pred.get("n_feeds") or 0
    data_ok = nf >= n_total_feeds and spread is not None and spread <= s.signal_max_spread
    checks.append(Check("Data", data_ok, f"{nf}/{n_total_feeds} feeds, spread "
                        + (f"{spread * 100:.1f}c" if spread is not None else "n/a")))
    sl = pred.get("secs_left")
    t_ok = _ok(sl) and s.signal_min_secs_left <= sl <= s.signal_max_secs_left
    checks.append(Check("Timing", t_ok, f"{sl:.0f}s left (allowed {s.signal_min_secs_left:.0f}-"
                        f"{s.signal_max_secs_left:.0f}s)" if _ok(sl) else "n/a"))
    ood = pred.get("ood")
    checks.append(Check("Familiar conditions", not ood,
                        "inputs inside the training range" if not ood else f"unusual inputs: {ood}"))
    g = pred.get("grade") or "D"
    checks.append(Check("Confidence", _ok(p_side) and p_side >= s.signal_min_confidence,
                        f"{'UP' if side == 'YES' else 'DOWN'} {p_side * 100:.0f}% (need "
                        f"{s.signal_min_confidence * 100:.0f}%)" if _ok(p_side) else "n/a"))
    checks.append(Check("Confidence grade A", g == "A", f"grade {g}"))
    ests = [pred.get(k) for k in ("p_market", "p_base", "p_lr", "p_lgbm_resid")]
    ests = [e for e in ests if _ok(e)]
    same = side is not None and len(ests) >= 3 and all((e >= 0.5) == (side == "YES") for e in ests)
    dis = pred.get("disagreement")
    agree = same and _ok(dis) and dis <= s.signal_max_disagreement
    checks.append(Check("Models agree", agree, f"{len(ests)} estimates, spread {dis:.3f}" if _ok(dis)
                        else "n/a"))
    checks.append(Check("Price worth paying", _ok(ask) and ask <= s.signal_max_price,
                        f"{side} ask {ask * 100:.1f}c (max {s.signal_max_price * 100:.0f}c)" if _ok(ask) else "no quote"))
    checks.append(Check("Edge after fees", _ok(edge) and edge >= s.signal_min_edge,
                        f"{edge * 100:+.1f}c per contract" + (f" (need +{s.signal_min_edge * 100:.0f}c)" if edge_mode else "")
                        if _ok(edge) else "no quote", gate=edge_mode))
    b1 = pred.get("buyers_1m")
    if _ok(b1) and side:
        against = (side == "YES" and b1 < 0.40) or (side == "NO" and b1 > 0.60)
        checks.append(Check("Order flow not against", not against, f"buyers {b1 * 100:.0f}% (1 min)"))
    else:
        checks.append(Check("Order flow not against", False, "flow not available"))
    candidate = side if all(c.ok or not c.gate for c in checks) else None
    prev = list(recent_sides or [])[-(s.signal_confirmations - 1):] if s.signal_confirmations > 1 else []
    stable = candidate is not None and len(prev) == s.signal_confirmations - 1 and all(x == candidate for x in prev)
    checks.append(Check("Stable", stable or s.signal_confirmations <= 1,
                        f"{(sum(x == candidate for x in prev) + 1) if candidate else 0}/{s.signal_confirmations} "
                        "consecutive snapshots"))
    fired = all(c.ok or not c.gate for c in checks)
    failed = next((c for c in checks if c.gate and not c.ok), None)
    return {
        "action": f"BUY {side}" if fired else "WAITING",
        "signal": side if fired else "WAIT",
        "candidate": candidate,            # side that passed everything except stability
        "side": side, "p_side": p_side, "ask": ask, "edge": edge,
        "reason": "all checks passed" if fired else f"{failed.name}: {failed.detail}",
        "checks": [c.as_dict() for c in checks],
    }
