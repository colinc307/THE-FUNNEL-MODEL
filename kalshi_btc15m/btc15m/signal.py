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

import numpy as np
from dataclasses import dataclass

from .config import Settings
from .fees import edge_after_fee
from .zones import price_action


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
    model_mode = s.signal_mode == "model"
    edge_mode = s.signal_mode == "edge"
    # model mode: direction from the market-free models (+ price action), not from the Kalshi price
    p = pred.get("p_model") if model_mode else pred.get("p_champion")
    if model_mode and not _ok(p):
        p = pred.get("p_base")
    side = None if not _ok(p) else ("YES" if p >= 0.5 else "NO")
    p_side = None if side is None else (p if side == "YES" else 1 - p)
    ask = pred.get("yes_ask") if side == "YES" else pred.get("no_ask") if side == "NO" else None
    if model_mode:   # what buying at the ask is worth if the market-free model is right
        edge = edge_after_fee(p_side, ask, coef=s.taker_fee_coef) if _ok(p_side) else None
    else:
        edge = pred.get("edge_yes") if side == "YES" else pred.get("edge_no") if side == "NO" else None
    checks: list[Check] = []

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
    checks.append(Check("Confidence grade A", g == "A", f"grade {g}" + (" (info: graded against the market)"
                                                                       if model_mode else ""), gate=not model_mode))
    if model_mode:   # only the models that never see the Kalshi price
        names = ("p_base", "p_baseline_cal", "p_lgbm_nomkt")
        ests = [e for e in (pred.get(k) for k in names) if _ok(e)]
        dis = float(np.std(ests)) if len(ests) > 1 else None
        same = side is not None and len(ests) >= 2 and all((e >= 0.5) == (side == "YES") for e in ests)
        agree = same and _ok(dis) and dis <= s.signal_max_disagreement
        detail = (f"{len(ests)} market-free estimates, spread {dis:.3f}" if _ok(dis) else
                  f"{len(ests)} market-free estimate(s): needs 2+ (run `btc15m train`)")
    else:
        ests = [pred.get(k) for k in ("p_market", "p_base", "p_lr", "p_lgbm_resid")]
        ests = [e for e in ests if _ok(e)]
        same = side is not None and len(ests) >= 3 and all((e >= 0.5) == (side == "YES") for e in ests)
        dis = pred.get("disagreement")
        agree = same and _ok(dis) and dis <= s.signal_max_disagreement
        detail = f"{len(ests)} estimates, spread {dis:.3f}" if _ok(dis) else "n/a"
    checks.append(Check("Models agree", agree, detail))
    pa_ok, pa_detail = price_action(side, pred.get("spot"), pred.get("strike"), pred.get("res_level"),
                                    pred.get("sup_level"), pred.get("brk_up_ago"), pred.get("brk_dn_ago"),
                                    pred.get("brk_up_level"), pred.get("brk_dn_level"))
    checks.append(Check("Price action (zones)", pa_ok, pa_detail, gate=model_mode))
    checks.append(Check("Price worth paying", _ok(ask) and ask <= s.signal_max_price,
                        f"{side} ask {ask * 100:.1f}c (max {s.signal_max_price * 100:.0f}c)" if _ok(ask) else "no quote"))
    # every mode: expected profit after the taker fee must clear the global floor (fee gate)
    need = max(s.signal_min_edge if (edge_mode or model_mode) else 0.0, s.min_edge_after_fees)
    checks.append(Check("Edge after fees", _ok(edge) and edge >= need,
                        f"{edge * 100:+.1f}c per contract (need +{need * 100:.0f}c)" if _ok(edge) else "no quote"))
    band, bok = pred.get("disagree_band"), pred.get("disagree_ok")
    checks.append(Check("Disagreement band proven", bool(bok),
                        "model agrees with the price (under 3 pts apart)" if not band else
                        f"band {band}: " + ("has made money out-of-sample" if bok else
                                            "not proven profitable yet (see reports/gate_report.md)"),
                        gate=edge_mode or model_mode))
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
