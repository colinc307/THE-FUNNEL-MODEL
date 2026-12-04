"""Screenshot Analysis: send a chart screenshot to Claude and get a structured read of it.

Optional: needs `pip install -e '.[vision]'` and Anthropic credentials
(`ant auth login`, or ANTHROPIC_API_KEY). The live Kalshi/spot context from the dashboard
is included so the read is about the current window. Advisory text only.
"""
from __future__ import annotations

import base64
import json

MODEL = "claude-opus-5-5"
MEDIA = {"image/png", "image/jpeg", "image/webp", "image/gif"}

PROMPT = """You are reviewing a trader's chart screenshot for a 15-minute Bitcoin up/down \
prediction market on Kalshi (YES wins if the 60-second average BTC price before close is at \
or above the target). Live context from our recorder (may be empty):
{context}

Describe only what the image actually shows. Be concrete and short:
1. What the chart is (instrument, timeframe, indicators visible).
2. Trend and momentum over the visible period.
3. Key levels visible (support/resistance, the target if shown), with prices if readable.
4. What would have to happen for UP and for DOWN in the remaining time.
5. A lean (UP, DOWN or NO CLEAR LEAN) with your confidence, and why.
Chart patterns are weak evidence over 15 minutes and the market price already reflects public \
information: say so when the picture is ambiguous, and prefer NO CLEAR LEAN over a guess. \
This is research, not financial advice."""


def _context(state: dict) -> str:
    m, sp, lean = state.get("market") or {}, state.get("spot") or {}, state.get("lean") or {}
    keep = {
        "ticker": m.get("ticker"), "seconds_left": m.get("secs_left"), "target": m.get("strike"),
        "btc_spot": sp.get("price"), "kalshi_yes_bid": m.get("yes_bid"), "kalshi_yes_ask": m.get("yes_ask"),
        "market_p_up": lean.get("p_up"), "buyers_share_60s": ((state.get("pressure") or {}).get("60s") or {}).get("buyers"),
    }
    return json.dumps({k: v for k, v in keep.items() if v is not None})


def analyse(image: bytes, media_type: str, state: dict) -> dict:
    if media_type not in MEDIA:
        return {"error": f"unsupported image type {media_type!r}; use PNG, JPEG, WebP or GIF"}
    try:
        import anthropic
    except ImportError:
        return {"error": "Screenshot analysis needs the Anthropic SDK: pip install -e '.[vision]', "
                         "then `ant auth login` (or set ANTHROPIC_API_KEY) and restart `btc15m web`."}
    client = anthropic.Anthropic()
    try:
        resp = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                             "data": base64.standard_b64encode(image).decode()}},
                {"type": "text", "text": PROMPT.format(context=_context(state))},
            ]}],
        )
    except anthropic.AuthenticationError:
        return {"error": "No valid Anthropic credentials: run `ant auth login` or set ANTHROPIC_API_KEY."}
    except anthropic.RateLimitError:
        return {"error": "Anthropic rate limit reached; try again shortly."}
    except anthropic.APIStatusError as e:
        return {"error": f"Anthropic API error {e.status_code}: {e.message}"}
    except anthropic.APIConnectionError:
        return {"error": "Could not reach the Anthropic API (network)."}
    if resp.stop_reason == "refusal":
        return {"error": "The model declined to analyse this image."}
    text = "\n".join(b.text for b in resp.content if b.type == "text")
    return {"analysis": text, "model": resp.model}
