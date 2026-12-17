"""Tests for the Predict exchange builder."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import cast
from unittest.mock import AsyncMock, MagicMock

import pytest
from eth_account import Account
from eth_account.messages import encode_defunct, encode_typed_data
from web3 import Web3

from predict_sdk import ChainId, LimitHelperInput, Side
from predict_sdk._internal.utils import eip712_wrap_hash
from predict_sdk.abis import PREDICT_POSITION_ABI
from predict_sdk.constants import KERNEL_DOMAIN_BY_CHAIN_ID, MAX_INT256, MAX_UINT256, ZERO_HASH
from predict_sdk.errors import InvalidExpirationError, MakerSignerMismatchError, MissingSignerError
from predict_sdk.logger import Logger
from predict_sdk.predict import (
    PREDICT_ADDRESSES_BY_CHAIN_ID,
    PREDICT_MAX_EXPIRATION_SECONDS,
    BuildPredictOrderInput,
    GatewayAuthorization,
    InvalidPredictOrderOptionsError,
    PredictApprovalOperation,
    PredictApprovalScope,
    PredictCreateOrderOptions,
    PredictNotDeployedError,
    PredictOrder,
    PredictOrderBuilder,
    PredictOrderBuilderOptions,
    PredictOrderStrategy,
    PredictRedemption,
    PredictRedemptionBatches,
    PredictSignedOrder,
    ReservedBalancePolicy,
    SelfTradePrevention,
    TimeInForce,
    get_category_id,
    get_condition_id,
    get_engine_id,
    group_redemptions,
)
from predict_sdk.predict.order_builder import make_predict_contracts
from predict_sdk.types import TransactionSuccess

ADDRESSES = PREDICT_ADDRESSES_BY_CHAIN_ID[ChainId.BNB_TESTNET]
TEST_PRIVATE_KEY = "0x" + "a" * 64
PREDICT_ACCOUNT = "0x2222222222222222222222222222222222222222"
ONE = 10**18

SIGNED_ORDER = PredictSignedOrder(
    salt="7",
    maker="0x00000000000000000000000000000000000000aa",
    position_id="12345",
    maker_amount="1000",
    taker_amount="2000",
    side=Side.BUY,
    expiration="1800000000",
    builder=ZERO_HASH,
    hash="0x" + "ab" * 32,
    signature="0x" + "11" * 65,
)


def make_builder(
    *,
    signer: bool = True,
    predict_account: str | None = None,
    addresses=ADDRESSES,
    chain_id: ChainId = ChainId.BNB_TESTNET,
) -> PredictOrderBuilder:
    """A builder with contracts on a provider-less Web3, so nothing touches the network."""
    web3 = Web3()
    return PredictOrderBuilder(
        chain_id=chain_id,
        addresses=addresses,
        generate_salt_fn=lambda: "1234",
        logger=Logger("ERROR"),
        signer=Account.from_key(TEST_PRIVATE_KEY) if signer else None,
        predict_account=predict_account,
        contracts=make_predict_contracts(web3, addresses) if signer else None,
        web3=web3 if signer else None,
    )


def sent_call(builder: PredictOrderBuilder):
    """The contract function the builder passed to `_handle_transaction_async`."""
    handle = builder._handle_transaction_async
    assert isinstance(handle, AsyncMock)
    handle.assert_called_once()
    return handle.call_args.args[0]


def mock_transactions(builder: PredictOrderBuilder) -> None:
    builder._handle_transaction_async = AsyncMock(return_value=TransactionSuccess())  # type: ignore[method-assign]


# a chain the sdk has no predict addresses for.
UNDEPLOYED_CHAIN_ID = cast(ChainId, 1)


class TestMake:
    def test_refuses_a_chain_without_predict_addresses(self):
        with pytest.raises(PredictNotDeployedError):
            PredictOrderBuilder.make(UNDEPLOYED_CHAIN_ID)

    def test_accepts_an_addresses_override(self):
        PredictOrderBuilder.make(
            ChainId.BNB_MAINNET, options=PredictOrderBuilderOptions(addresses=ADDRESSES)
        )

    def test_reads_and_writes_through_the_rpc_the_caller_names(self):
        builder = PredictOrderBuilder.make(
            ChainId.BNB_MAINNET,
            signer=TEST_PRIVATE_KEY,
            options=PredictOrderBuilderOptions(
                addresses=ADDRESSES, rpc_url="https://node.example/rpc"
            ),
        )

        assert builder._web3 is not None
        assert builder._web3.provider.endpoint_uri == "https://node.example/rpc"

    def test_falls_back_to_the_public_endpoint(self):
        builder = PredictOrderBuilder.make(
            ChainId.BNB_MAINNET,
            signer=TEST_PRIVATE_KEY,
            options=PredictOrderBuilderOptions(addresses=ADDRESSES),
        )

        assert builder._web3 is not None
        assert builder._web3.provider.endpoint_uri == "https://bsc-dataseed.bnbchain.org/"


class TestHashing:
    def order(self, side: Side, expiration: str, builder: str) -> PredictOrder:
        return PredictOrder(
            salt="7",
            maker="0x00000000000000000000000000000000000000aa",
            position_id="12345",
            maker_amount="1000",
            taker_amount="2000",
            side=side,
            expiration=expiration,
            builder=builder,
        )

    def test_matches_the_testnet_exchanges_hash_order(self):
        # from `hashOrder` on the testnet exchange at 0x888888aE7C528E2Cff3118c9035AF526829Ddb5D.
        builder = make_builder(signer=False)
        typed_data = builder.build_typed_data(self.order(Side.SELL, "1800000000", "0x" + "b1" * 32))
        assert (
            builder.build_typed_data_hash(typed_data)
            == "0xe8b753960885520204d592d747b296fa43de405440a7a8cd338151f6defbcb36"
        )

    @pytest.mark.parametrize(
        ("side", "expected"),
        [
            (Side.BUY, "0x74b35f36f42ec3a56888d82b3508ba41ef58a5e4d6b2714dbda6ca100873cc7c"),
            (Side.SELL, "0x2b5fc06456fd5cf1082b891191dc128ef00e0275802f612349ac5e4e3ce9bab2"),
        ],
    )
    def test_matches_the_backends_vector(self, side: Side, expected: str):
        # the vector of the backend's `hash_order_v2` tests (exchange 0x1000…0001 on chain 56).
        from dataclasses import replace

        builder = make_builder(
            signer=False,
            chain_id=ChainId.BNB_MAINNET,
            addresses=replace(ADDRESSES, EXCHANGE="0x1000000000000000000000000000000000000001"),
        )
        typed_data = builder.build_typed_data(self.order(side, "0", ZERO_HASH))
        assert builder.build_typed_data_hash(typed_data) == expected

    def test_signs_under_the_exchanges_domain(self):
        builder = make_builder(signer=False)
        assert builder.build_typed_data(SIGNED_ORDER).domain == {
            "name": "predict.fun Exchange",
            "version": "1",
            "chainId": 97,
            "verifyingContract": ADDRESSES.EXCHANGE,
        }


class TestBuildOrder:
    MAKER = "0x00000000000000000000000000000000000000aa"

    def input(self, **overrides) -> BuildPredictOrderInput:
        values = {
            "side": Side.BUY,
            "position_id": 7001,
            "maker_amount": 4 * ONE,
            "taker_amount": 10 * ONE,
            "maker": self.MAKER,
        }
        values.update(overrides)
        return BuildPredictOrderInput(**values)

    def test_limit_defaults_to_the_latest_expiration_the_api_accepts(self):
        before = int(time.time())
        order = make_builder(signer=False).build_order(PredictOrderStrategy.LIMIT, self.input())
        assert order.maker == self.MAKER
        assert order.salt == "1234"
        assert order.position_id == "7001"
        assert order.builder == ZERO_HASH
        assert before + PREDICT_MAX_EXPIRATION_SECONDS - 3600 < int(order.expiration)
        assert int(order.expiration) <= before + PREDICT_MAX_EXPIRATION_SECONDS

    def test_market_expires_in_five_minutes(self):
        before = int(time.time())
        order = make_builder(signer=False).build_order(PredictOrderStrategy.MARKET, self.input())
        assert before + 300 <= int(order.expiration) <= before + 301

    @pytest.mark.parametrize("offset", [60, PREDICT_MAX_EXPIRATION_SECONDS + 60])
    def test_refuses_an_expiration_outside_the_window(self, offset: int):
        expires_at = datetime.fromtimestamp(time.time() + offset, tz=timezone.utc)
        with pytest.raises(InvalidExpirationError):
            make_builder(signer=False).build_order(
                PredictOrderStrategy.LIMIT, self.input(expires_at=expires_at)
            )

    def test_needs_a_maker_without_a_signer(self):
        with pytest.raises(MissingSignerError):
            make_builder(signer=False).build_order(
                PredictOrderStrategy.LIMIT, self.input(maker=None)
            )

    def test_uses_the_signer_and_refuses_a_different_maker(self):
        builder = make_builder()
        signer = Account.from_key(TEST_PRIVATE_KEY).address
        assert (
            builder.build_order(PredictOrderStrategy.LIMIT, self.input(maker=None)).maker == signer
        )
        with pytest.raises(MakerSignerMismatchError):
            builder.build_order(PredictOrderStrategy.LIMIT, self.input())


class TestSigning:
    def build(self, builder: PredictOrderBuilder):
        order = builder.build_order(
            PredictOrderStrategy.LIMIT,
            BuildPredictOrderInput(
                side=Side.BUY, position_id=7001, maker_amount=4 * ONE, taker_amount=10 * ONE
            ),
        )
        return builder.build_typed_data(order)

    def test_signs_as_an_eoa(self):
        builder = make_builder()
        typed_data = self.build(builder)
        signed = builder.sign_typed_data_order(typed_data)

        assert signed.hash == builder.build_typed_data_hash(typed_data)
        recovered = Account.recover_message(
            encode_typed_data(full_message=builder._structured(typed_data)),
            signature=signed.signature,
        )
        assert recovered == Account.from_key(TEST_PRIVATE_KEY).address

    def test_signs_as_a_predict_account_through_its_kernel_validator(self):
        builder = make_builder(predict_account=PREDICT_ACCOUNT)
        signed = builder.sign_typed_data_order(self.build(builder))

        assert signed.maker == PREDICT_ACCOUNT
        prefix = ("0x01" + ADDRESSES.ECDSA_VALIDATOR[2:]).lower()
        assert signed.signature.lower().startswith(prefix)

        digest = eip712_wrap_hash(
            signed.hash,
            {
                **KERNEL_DOMAIN_BY_CHAIN_ID[ChainId.BNB_TESTNET],
                "verifyingContract": PREDICT_ACCOUNT,
            },
        )
        recovered = Account.recover_message(
            encode_defunct(primitive=bytes.fromhex(digest[2:])),
            signature="0x" + signed.signature[len(prefix) :],
        )
        assert recovered == Account.from_key(TEST_PRIVATE_KEY).address

    def test_needs_a_signer(self):
        builder = make_builder(signer=False)
        with pytest.raises(MissingSignerError):
            builder.sign_typed_data_order(builder.build_typed_data(SIGNED_ORDER))


class TestCreateOrderBody:
    builder = make_builder(signer=False)
    limit = builder.get_limit_order_amounts(
        LimitHelperInput(side=Side.BUY, price_per_share_wei=4 * ONE // 10, quantity_wei=10 * ONE)
    )

    def market(self):
        from dataclasses import replace

        return replace(self.limit, slippage_bps=50, is_min_amount_out=True)

    def test_gtd_in_the_wire_format(self):
        body = self.builder.build_create_order_body(
            SIGNED_ORDER,
            self.limit,
            PredictCreateOrderOptions(
                time_in_force=TimeInForce.GTD,
                self_trade_prevention=SelfTradePrevention.CANCEL_MAKER,
            ),
        )
        assert body == {
            "order": {
                "salt": "7",
                "maker": SIGNED_ORDER.maker,
                "positionId": "12345",
                "makerAmount": "1000",
                "takerAmount": "2000",
                "side": 0,
                "expiration": 1_800_000_000,
                "signature": SIGNED_ORDER.signature,
                "builder": ZERO_HASH,
                "hash": SIGNED_ORDER.hash,
            },
            "price": "400000000000000000",
            "timeInForce": "GTD",
            "isPostOnly": False,
            "selfTradePrevention": "CANCEL_MAKER",
        }

    @pytest.mark.parametrize("time_in_force", [TimeInForce.IOC, TimeInForce.FOK])
    def test_immediate_orders_carry_the_slippage(self, time_in_force: TimeInForce):
        body = self.builder.build_create_order_body(
            SIGNED_ORDER,
            self.market(),
            PredictCreateOrderOptions(
                time_in_force=time_in_force,
                self_trade_prevention=SelfTradePrevention.CANCEL_TAKER,
                reserved_balance_policy=ReservedBalancePolicy.REJECT_MARKET_ORDER,
            ),
        )
        assert body["timeInForce"] == time_in_force.value
        assert body["slippageBps"] == 50
        assert body["isMinAmountOut"] is True
        assert body["reservedBalancePolicy"] == "REJECT_MARKET_ORDER"
        assert "isPostOnly" not in body

    def test_explicit_price(self):
        body = self.builder.build_create_order_body(
            SIGNED_ORDER,
            self.market(),
            PredictCreateOrderOptions(
                time_in_force=TimeInForce.IOC,
                self_trade_prevention=SelfTradePrevention.CANCEL_MAKER,
                price=41 * ONE // 100,
            ),
        )
        assert body["price"] == "410000000000000000"

    def test_refuses_options_that_do_not_apply(self):
        with pytest.raises(InvalidPredictOrderOptionsError):
            self.builder.build_create_order_body(
                SIGNED_ORDER,
                self.market(),
                PredictCreateOrderOptions(
                    time_in_force=TimeInForce.IOC,
                    self_trade_prevention=SelfTradePrevention.CANCEL_MAKER,
                    is_post_only=True,
                ),
            )
        with pytest.raises(InvalidPredictOrderOptionsError):
            self.builder.build_create_order_body(
                SIGNED_ORDER,
                self.limit,
                PredictCreateOrderOptions(
                    time_in_force=TimeInForce.GTD,
                    self_trade_prevention=SelfTradePrevention.CANCEL_MAKER,
                    reserved_balance_policy=ReservedBalancePolicy.SKIP_RESERVED_BALANCE_CHECKS,
                ),
            )


class TestApprovals:
    builder = make_builder(signer=False)

    def ids(self, scope: PredictApprovalScope) -> list[str]:
        return [s.id for s in self.builder.get_approval_steps(scope)]

    def test_steps_per_operation(self):
        trade = PredictApprovalOperation.TRADE
        assert self.ids(PredictApprovalScope(trade, Side.BUY)) == ["ERC20_ALLOWANCE:EXCHANGE"]
        assert self.ids(PredictApprovalScope(trade, Side.SELL)) == []
        assert self.ids(PredictApprovalScope(trade)) == ["ERC20_ALLOWANCE:EXCHANGE"]
        assert self.ids(PredictApprovalScope(PredictApprovalOperation.SPLIT)) == [
            "ERC20_ALLOWANCE:GATEWAY"
        ]
        for operation in (
            PredictApprovalOperation.MERGE,
            PredictApprovalOperation.REDEEM,
            PredictApprovalOperation.CONVERT,
        ):
            assert self.ids(PredictApprovalScope(operation)) == []

    def test_step_shape(self):
        exchange, gateway = self.builder.get_all_approval_steps()
        assert (exchange.type, exchange.spender, exchange.token, exchange.label) == (
            "ERC20_ALLOWANCE",
            ADDRESSES.EXCHANGE,
            ADDRESSES.USDT,
            "Exchange Allowance",
        )
        assert (gateway.spender, gateway.label) == (ADDRESSES.GATEWAY, "Split Allowance")

    def test_satisfied_at_max_int256(self):
        builder = make_builder()
        usdt = MagicMock()
        usdt.functions.allowance.return_value.call.side_effect = [MAX_INT256, 10]
        builder._contracts.usdt = usdt  # type: ignore[union-attr]
        step = builder.get_all_approval_steps()[0]
        assert builder.check_approval(step) is True
        assert builder.check_approval(step) is False

    def test_approves_max_uint256(self):
        builder = make_builder()
        mock_transactions(builder)
        builder.set_approval(builder.get_all_approval_steps()[1])
        call = sent_call(builder)
        assert call.abi_element_identifier == "approve(address,uint256)"
        assert call.args == (ADDRESSES.GATEWAY, MAX_UINT256)

    def test_runs_and_skips_satisfied_steps(self):
        builder = make_builder()
        builder.check_approval_async = AsyncMock(return_value=True)  # type: ignore[method-assign]
        builder.set_approval_async = AsyncMock()  # type: ignore[method-assign]
        report = builder.run_approvals(builder.get_all_approval_steps())
        assert report.success
        assert [s.status for s in report.steps] == ["skipped", "skipped"]
        builder.set_approval_async.assert_not_called()

    def test_needs_a_signer(self):
        with pytest.raises(MissingSignerError):
            self.builder.set_approval(self.builder.get_all_approval_steps()[0])


class TestExchangeWrites:
    def test_cancel_orders_sends_the_signed_orders(self):
        builder = make_builder()
        mock_transactions(builder)
        builder.cancel_orders([SIGNED_ORDER])
        call = sent_call(builder)
        assert call.abi_element_identifier.startswith("cancelOrders(")
        (orders,) = call.args
        assert orders[0][2] == 12345
        assert orders[0][8] == bytes.fromhex("11" * 65)

    def test_cancel_nothing(self):
        assert make_builder(signer=False).cancel_orders([]).success

    def test_goes_through_the_kernel_for_a_predict_account(self):
        builder = make_builder(predict_account=PREDICT_ACCOUNT)
        mock_transactions(builder)
        builder.self_exclude()

        execute = sent_call(builder)
        assert execute.abi_element_identifier.startswith("execute(")
        mode, calldata = execute.args
        assert mode == bytes(32)
        exchange = builder.contracts.exchange  # type: ignore[union-attr]
        expected = exchange.encode_abi(abi_element_identifier="selfExclude", args=[])
        assert calldata == (
            bytes.fromhex(ADDRESSES.EXCHANGE[2:]) + bytes(32) + bytes.fromhex(expected[2:])
        )

    def test_needs_a_signer(self):
        with pytest.raises(MissingSignerError):
            make_builder(signer=False).cancel_orders([SIGNED_ORDER])


class TestGateway:
    AUTH = GatewayAuthorization(
        valid_from="1757000000", ref_block="123", nonce="4", signature="0x" + "22" * 65
    )
    PAYLOAD = (1757000000, 123, 4, bytes.fromhex("22" * 65))
    EMPTY_PAYLOAD = (0, 0, 0, b"")

    def test_authorization_from_the_api(self):
        auth = GatewayAuthorization.from_api(
            {"validFrom": "1", "refBlock": "2", "nonce": "3", "signature": "0x44"}
        )
        assert (auth.valid_from, auth.ref_block, auth.nonce, auth.signature) == (
            "1",
            "2",
            "3",
            "0x44",
        )

    @pytest.mark.parametrize(
        ("method", "function"),
        [
            ("split", "split"),
            ("merge", "merge"),
            ("split_into_yes_set", "splitIntoYesSet"),
            ("merge_yes_set", "mergeYesSet"),
            ("split_into_no_set", "splitIntoNoSet"),
            ("merge_no_set", "mergeNoSet"),
            ("convert_no", "convertNo"),
            ("reduce", "reduce"),
        ],
    )
    def test_calls_the_gateway_with_the_authorization(self, method: str, function: str):
        builder = make_builder()
        mock_transactions(builder)
        getattr(builder, method)(0x123, 5 * ONE, self.AUTH)
        call = sent_call(builder)
        assert call.abi_element_identifier.startswith(f"{function}(")
        assert call.args == (0x123, 5 * ONE, self.PAYLOAD)

    def test_redeems_in_one_batch_per_engine(self):
        binary = (2 << 240) | 0x1000
        neg_risk = (3 << 240) | 0x2000
        builder = make_builder()
        mock_transactions(builder)
        redemptions = [
            PredictRedemption(binary, 1),
            PredictRedemption(neg_risk, 2),
            PredictRedemption(binary + 1, 3),
        ]
        assert group_redemptions(redemptions) == PredictRedemptionBatches(
            position_ids=[[binary, binary + 1], [neg_risk]], amounts=[[1, 3], [2]]
        )

        builder.redeem(redemptions, self.AUTH)
        call = sent_call(builder)
        assert call.abi_element_identifier.startswith("redeem(")
        assert call.args == ([[binary, binary + 1], [neg_risk]], [[1, 3], [2]], self.PAYLOAD)

    @pytest.mark.parametrize(
        ("method", "function"),
        [
            ("merge", "merge"),
            ("merge_yes_set", "mergeYesSet"),
            ("merge_no_set", "mergeNoSet"),
            ("reduce", "reduce"),
        ],
    )
    def test_exits_send_an_empty_authorization_when_none_is_given(self, method: str, function: str):
        builder = make_builder()
        mock_transactions(builder)
        getattr(builder, method)(0x123, 5 * ONE)
        call = sent_call(builder)
        assert call.abi_element_identifier.startswith(f"{function}(")
        assert call.args == (0x123, 5 * ONE, self.EMPTY_PAYLOAD)

    def test_redeems_with_an_empty_authorization_when_none_is_given(self):
        binary = (2 << 240) | 0x1000
        builder = make_builder()
        mock_transactions(builder)
        builder.redeem([PredictRedemption(binary, 1)])
        assert sent_call(builder).args == ([[binary]], [[1]], self.EMPTY_PAYLOAD)

    def test_redeem_nothing(self):
        assert make_builder(signer=False).redeem([]).success


class TestPosition:
    def test_knows_the_freeze_errors(self):
        errors = {e["name"]: e for e in PREDICT_POSITION_ABI if e["type"] == "error"}
        for name in ("Position__Frozen", "Position__NotFrozen"):
            assert [i["type"] for i in errors[name]["inputs"]] == ["address"]


class TestPositionIds:
    def test_derives_the_condition_category_and_engine(self):
        # [oracleId 3 | engineId 2 | topicId | cardinality 4 | free | ordinal 1 | outcome NO]
        category_id = (3 << 232) | (2 << 224) | (0xABCDEF << 64) | (4 << 56)
        condition_id = (category_id << 8) | 1
        position_id = (condition_id << 8) | 1

        assert get_condition_id(position_id) == condition_id
        assert get_category_id(position_id) == category_id
        assert get_engine_id(position_id) == 2
        assert get_condition_id(str(position_id)) == condition_id
