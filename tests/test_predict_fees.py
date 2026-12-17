"""Tests for the Predict exchange fee and the fee-aware market buy amounts."""

from __future__ import annotations

import pytest

from predict_sdk import ChainId, MarketHelperValueInput, Side
from predict_sdk.errors import InvalidQuantityError
from predict_sdk.predict import (
    PredictBidTerms,
    PredictMarketFees,
    PredictOrderBuilder,
    TimeInForce,
    get_predict_buy_fee,
    get_predict_fill_fee,
    get_predict_max_fee,
)
from predict_sdk.types import Book

ONE = 10**18
FEES = PredictMarketFees(fee_rate_bps=200, maker_fee_bps=0, fee_exponent=1, decimal_precision=2)
BOOK = Book(market_id=1, update_timestamp_ms=0, asks=[(0.6, 1000.0)], bids=[])


def wei(value: str) -> int:
    whole, _, fraction = value.partition(".")
    return int(whole) * ONE + int(fraction.ljust(18, "0") or "0")


@pytest.fixture
def builder() -> PredictOrderBuilder:
    return PredictOrderBuilder.make(ChainId.BNB_TESTNET)


@pytest.mark.parametrize(("fee_exponent", "expected"), [(1, "0.48"), (2, "0.1152")])
def test_fill_fee_is_rate_times_the_curve_times_shares(fee_exponent: int, expected: str) -> None:
    assert get_predict_fill_fee(200, fee_exponent, wei("0.6"), wei("100")) == wei(expected)


@pytest.mark.parametrize("price_wei", [0, wei("1.01")])
def test_fill_fee_is_nothing_outside_the_price_range(price_wei: int) -> None:
    assert get_predict_fill_fee(200, 1, price_wei, wei("100")) == 0


def test_buy_fee_prices_each_level_at_its_own_price() -> None:
    asks = [(0.5, 10.0), (0.6, 100.0)]
    assert get_predict_buy_fee(FEES, asks, wei("50")) == wei("0.242")


BID = {"maker_amount": wei("60"), "taker_amount": wei("100")}


def test_market_buy_is_held_at_the_lowest_tick() -> None:
    max_fee = get_predict_max_fee(FEES, PredictBidTerms(**BID, time_in_force=TimeInForce.IOC))
    assert wei("1.18812") <= max_fee < wei("1.18813")


def test_plain_limit_buy_is_held_like_one_that_may_take() -> None:
    gtd = get_predict_max_fee(FEES, PredictBidTerms(**BID, time_in_force=TimeInForce.GTD))
    fok = get_predict_max_fee(FEES, PredictBidTerms(**BID, time_in_force=TimeInForce.FOK))
    assert gtd == fok


def test_post_only_buy_holds_nothing() -> None:
    bid = PredictBidTerms(**BID, time_in_force=TimeInForce.GTD, is_post_only=True)
    assert get_predict_max_fee(FEES, bid) == 0


def test_held_at_the_curve_peak_when_in_reach() -> None:
    fees = PredictMarketFees(200, 0, 2, 2)
    max_fee = get_predict_max_fee(fees, PredictBidTerms(**BID, time_in_force=TimeInForce.IOC))
    assert wei("0.17777") <= max_fee < wei("0.17779")


def test_held_at_the_signed_price_when_below_the_curve_peak() -> None:
    fees = PredictMarketFees(200, 0, 2, 2)
    bid = PredictBidTerms(wei("20"), wei("100"), TimeInForce.IOC)
    assert get_predict_max_fee(fees, bid) == wei("0.0512")


def test_buy_with_fee_keeps_the_order_and_fee_inside_the_total(
    builder: PredictOrderBuilder,
) -> None:
    total = wei("50")
    data = MarketHelperValueInput(side=Side.BUY, value_wei=total)
    buy = builder.get_market_buy_amounts_with_fee(data, BOOK, FEES)
    assert wei("49.99") < buy.maker_amount + buy.fee_wei <= total
    assert buy.fee_wei == get_predict_buy_fee(FEES, BOOK.asks, buy.amount)


def test_buy_with_fee_refuses_a_total_under_the_minimum(builder: PredictOrderBuilder) -> None:
    data = MarketHelperValueInput(side=Side.BUY, value_wei=wei("1"))
    with pytest.raises(InvalidQuantityError):
        builder.get_market_buy_amounts_with_fee(data, BOOK, FEES)


def test_max_buy_fits_the_hold_in_the_balance(builder: PredictOrderBuilder) -> None:
    balance = wei("50")
    buy = builder.get_max_market_buy_amounts(balance, BOOK, FEES)
    assert buy.maker_amount + buy.max_fee_wei <= balance
    assert buy.maker_amount > wei("49")
    assert buy.maker_amount + buy.fee_wei < balance
