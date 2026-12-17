"""The Predict exchange's fee: what a fill is charged, and what a buy must hold to be placed."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from predict_sdk._internal.utils import float_to_wei
from predict_sdk.predict.constants import TimeInForce
from predict_sdk.types import DepthLevel, OrderAmounts

ONE = 10**18
BPS = 10_000
# a signed price may sit up to 1% under the price the book quotes.
PRICE_SLACK = 990_000_000_000_000_000


@dataclass
class PredictMarketFees:
    """
    A market's fee parameters, as `GET /markets` returns them.

    `fee_rate_bps` is the taker rate. A referred wallet pays a discounted taker rate, which the fee
    estimate endpoint returns as `takerFeeBps`. Passing that in its place makes every figure here
    exact for that wallet. The market's own rate overstates the fee a referred wallet pays.
    """

    fee_rate_bps: int
    maker_fee_bps: int
    fee_exponent: int
    decimal_precision: int


@dataclass
class PredictBidTerms:
    """What a bid signs, and how long it may live, which together decide the most fee it can be charged."""

    maker_amount: int
    taker_amount: int
    time_in_force: TimeInForce
    is_post_only: bool = False
    """Only read for a GTD order."""


@dataclass
class PredictMarketBuyAmounts(OrderAmounts):
    """A market buy's amounts, with the fee it is estimated to pay and the fee order creation holds."""

    fee_wei: int = 0
    """The taker fee at the book's current prices, paid on top of what the fills cost."""
    max_fee_wei: int = 0
    """The most fee the order can be charged. The balance must cover `maker_amount + max_fee_wei`."""


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _fee_multiplier(price_wei: int, exponent: int, div: Callable[[int, int], int]) -> int:
    """`(p(1 - p))^exponent` at 1e18, rounded the same way at every step."""
    base = div(price_wei * (ONE - price_wei), ONE)
    multiplier = ONE
    for _ in range(exponent):
        multiplier = div(multiplier * base, ONE)
    return multiplier


def get_predict_fill_fee(
    fee_rate_bps: int, fee_exponent: int, price_wei: int, shares_wei: int
) -> int:
    """
    The fee charged on one fill, in USDT wei: `rate × (p(1 - p))^exponent × shares`, rounded down.

    A buyer pays it on top of what the fill costs and a seller has it taken from the proceeds. A
    fill at a price of zero, or above one, is charged nothing.
    """
    if fee_rate_bps <= 0 or price_wei <= 0 or price_wei > ONE:
        return 0
    multiplier = _fee_multiplier(price_wei, fee_exponent, lambda a, b: a // b)
    return fee_rate_bps * multiplier * shares_wei // (BPS * ONE)


def get_predict_buy_fee(fees: PredictMarketFees, asks: list[DepthLevel], shares_wei: int) -> int:
    """The taker fee a buy of `shares_wei` pays sweeping `asks`, each level at its own price."""
    remaining_wei = shares_wei
    fee_wei = 0
    for price, qty in asks:
        if remaining_wei <= 0:
            break
        filled_wei = min(float_to_wei(qty, ONE), remaining_wei)
        fee_wei += get_predict_fill_fee(
            fees.fee_rate_bps, fees.fee_exponent, float_to_wei(price, ONE), filled_wei
        )
        remaining_wei -= filled_wei
    return fee_wei


def get_predict_max_fee(fees: PredictMarketFees, bid: PredictBidTerms) -> int:
    """
    The most fee a bid can ever be charged, which order creation requires on top of `maker_amount`.
    A post-only order can only rest, so it is held at the market's maker rate and its signed price.

    Spending a fixed amount, the fee per dollar follows `(p(1 - p))^e / p`, which is largest at
    `(e - 1) / (2e - 1)`. The fee is held at that price, but no lower than the cheapest price the
    order can reach and no higher than its signed price. An order that may take can fill as low as
    the book's lowest quote, so with an exponent of 1 it is held at nearly the full rate whatever
    the book's price.
    """
    is_post_only = bid.time_in_force == TimeInForce.GTD and bid.is_post_only
    can_take = not is_post_only
    can_rest = bid.time_in_force == TimeInForce.GTD
    fee_rate_bps = max(fees.maker_fee_bps, fees.fee_rate_bps)
    if not can_take:
        fee_rate_bps = fees.maker_fee_bps
    if not can_rest:
        fee_rate_bps = fees.fee_rate_bps
    if fee_rate_bps <= 0 or bid.taker_amount == 0:
        return 0

    signed_price_wei = bid.maker_amount * ONE // bid.taker_amount
    places = min(max(fees.decimal_precision, 0), 18)
    floor_price_wei = (ONE // 10**places) * PRICE_SLACK // ONE if can_take else signed_price_wei
    exponent = fees.fee_exponent
    peak_wei = 0 if exponent <= 1 else (exponent - 1) * ONE // (2 * exponent - 1)
    price_wei = min(max(peak_wei, floor_price_wei), signed_price_wei)
    if price_wei <= 0 or price_wei > ONE:
        return 0

    shares_wei = _ceil_div(bid.maker_amount * ONE, price_wei)
    multiplier = _fee_multiplier(price_wei, exponent, _ceil_div)
    return _ceil_div(fee_rate_bps * multiplier * shares_wei, BPS * ONE)
