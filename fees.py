"""Kalshi trading-fee math.

Kalshi fee schedule (general taker fee, used by KXBTC15M: fee_type=quadratic, multiplier=1):
    fee = round_up(M * 0.07 * C * P * (1 - P))
P = price in dollars, C = contracts, rounded UP to the fee increment
(next cent for broker-cleared accounts; $0.0001 for direct members).
Settlement is free. Re-check https://kalshi.com/fee-schedule before trusting results.
"""
from decimal import ROUND_CEILING, Decimal

import config


def taker_fee(price: float, contracts: int = 1, rate: float = None,
              multiplier: float = None, rounding: float = None) -> float:
    """Total fee in dollars for one taker order of `contracts` at `price`."""
    rate = config.FEE_RATE if rate is None else rate
    multiplier = config.FEE_MULTIPLIER if multiplier is None else multiplier
    rounding = config.FEE_ROUNDING if rounding is None else rounding
    if not 0.0 < price < 1.0:
        raise ValueError(f"price must be between 0 and 1 dollars, got {price}")
    if contracts <= 0:
        raise ValueError("contracts must be positive")
    raw = (Decimal(str(multiplier)) * Decimal(str(rate)) * Decimal(contracts)
           * Decimal(str(price)) * (Decimal(1) - Decimal(str(price))))
    step = Decimal(str(rounding))
    return float((raw / step).to_integral_value(rounding=ROUND_CEILING) * step)


def fee_per_contract(price: float, contracts: int = None) -> float:
    contracts = config.CONTRACTS_PER_TRADE if contracts is None else contracts
    return taker_fee(price, contracts) / contracts


def trade_pnl(price: float, contracts: int, won: bool) -> float:
    """P&L in dollars of buying `contracts` at `price` (taker), held to settlement."""
    fee = taker_fee(price, contracts)
    gross = (1.0 - price) * contracts if won else -price * contracts
    return gross - fee
