import pytest

from fees import fee_per_contract, taker_fee, trade_pnl

# Values from Kalshi's published general fee table (cent rounding).
TABLE = [(0.01, 1, 0.01), (0.01, 100, 0.07), (0.05, 100, 0.34), (0.10, 100, 0.63),
         (0.25, 100, 1.32), (0.50, 100, 1.75), (0.65, 100, 1.60), (0.75, 100, 1.32),
         (0.90, 100, 0.63), (0.50, 1, 0.02), (0.20, 1, 0.02), (0.85, 1, 0.01)]


@pytest.mark.parametrize("price,contracts,expected", TABLE)
def test_matches_published_table(price, contracts, expected):
    assert taker_fee(price, contracts, rate=0.07, multiplier=1, rounding=0.01) == pytest.approx(expected)


def test_rounds_up_not_nearest():
    # 0.07 * 10 * 0.5 * 0.5 = 0.175 -> 0.18
    assert taker_fee(0.5, 10, rounding=0.01) == pytest.approx(0.18)


def test_exact_cent_not_bumped():
    # 0.07 * 100 * .5 * .5 = 1.75 exactly; float error must not push it to 1.76
    assert taker_fee(0.5, 100, rounding=0.01) == pytest.approx(1.75)


def test_fine_rounding_direct_members():
    assert taker_fee(0.5, 1, rounding=0.0001) == pytest.approx(0.0175)


def test_symmetric_in_price():
    assert taker_fee(0.3, 100) == taker_fee(0.7, 100)


def test_maker_rate():
    assert taker_fee(0.5, 100, rate=0.0175) == pytest.approx(0.44)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.2])
def test_rejects_bad_price(bad):
    with pytest.raises(ValueError):
        taker_fee(bad, 1)


def test_pnl_win_and_loss():
    fee = taker_fee(0.40, 10, rounding=0.01)          # 0.168 -> 0.17
    assert fee == pytest.approx(0.17)
    assert trade_pnl(0.40, 10, True) == pytest.approx(6.0 - fee)
    assert trade_pnl(0.40, 10, False) == pytest.approx(-4.0 - fee)


def test_fee_per_contract():
    assert fee_per_contract(0.5, 10) == pytest.approx(0.018)
