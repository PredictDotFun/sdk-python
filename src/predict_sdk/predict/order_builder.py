"""PredictOrderBuilder: orders and Gateway operations on the Predict exchange."""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import Callable, Coroutine
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast, overload

from eth_account import Account
from eth_account.messages import _hash_eip191_message, encode_typed_data
from eth_account.signers.local import LocalAccount
from web3 import Web3
from web3.middleware import ExtraDataToPOAMiddleware

from predict_sdk._internal.contracts import make_contract
from predict_sdk._internal.utils import generate_order_salt
from predict_sdk.abis import (
    ECDSA_VALIDATOR_ABI,
    ERC20_ABI,
    KERNEL_ABI,
    PREDICT_EXCHANGE_ABI,
    PREDICT_GATEWAY_ABI,
    PREDICT_POSITION_ABI,
)
from predict_sdk.constants import (
    ADDRESSES_BY_CHAIN_ID,
    EIP712_DOMAIN,
    FIVE_MINUTES_SECONDS,
    MAX_INT256,
    MAX_UINT256,
    RPC_URLS_BY_CHAIN_ID,
    ZERO_HASH,
    ChainId,
    Side,
)
from predict_sdk.errors import (
    FailedOrderSignError,
    FailedTypedDataEncoderError,
    InvalidExpirationError,
    InvalidQuantityError,
    InvalidSignerError,
    MakerSignerMismatchError,
    MissingSignerError,
)
from predict_sdk.logger import Logger
from predict_sdk.order_builder import OrderBuilder
from predict_sdk.predict.constants import (
    PREDICT_ADDRESSES_BY_CHAIN_ID,
    PREDICT_APPROVAL_CHECKING,
    PREDICT_APPROVAL_CONFIRMED,
    PREDICT_APPROVAL_FAILED,
    PREDICT_APPROVAL_SKIPPED,
    PREDICT_APPROVAL_SUBMITTING,
    PREDICT_ERC20_ALLOWANCE,
    PREDICT_EXCHANGE_ALLOWANCE_STEP_COPY,
    PREDICT_EXCHANGE_ALLOWANCE_STEP_ID,
    PREDICT_EXPIRATION_MARGIN_SECONDS,
    PREDICT_GATEWAY_ALLOWANCE_STEP_COPY,
    PREDICT_GATEWAY_ALLOWANCE_STEP_ID,
    PREDICT_MAX_EXPIRATION_SECONDS,
    PREDICT_MIN_EXPIRATION_SECONDS,
    PREDICT_ORDER_PRIMARY_TYPE,
    PREDICT_ORDER_STRUCTURE,
    PREDICT_PROTOCOL_NAME,
    PREDICT_PROTOCOL_VERSION,
    PredictApprovalOperation,
    PredictOrderStrategy,
    TimeInForce,
)
from predict_sdk.predict.errors import InvalidPredictOrderOptionsError, PredictNotDeployedError
from predict_sdk.predict.fees import (
    PredictBidTerms,
    PredictMarketBuyAmounts,
    PredictMarketFees,
    get_predict_buy_fee,
    get_predict_max_fee,
)
from predict_sdk.predict.types import (
    BuildPredictOrderInput,
    GatewayAuthorization,
    PredictAddresses,
    PredictApprovalScope,
    PredictContracts,
    PredictCreateOrderOptions,
    PredictOrder,
    PredictOrderBuilderOptions,
    PredictOrderState,
    PredictRedemption,
    PredictSignedOrder,
)
from predict_sdk.predict.utils import group_redemptions
from predict_sdk.types import (
    ApprovalCheck,
    ApprovalProgress,
    ApprovalRunReport,
    ApprovalStep,
    ApprovalStepResult,
    Book,
    EIP712TypedData,
    LimitHelperInput,
    MarketHelperInput,
    MarketHelperValueInput,
    OrderAmounts,
    TransactionFail,
    TransactionResult,
    TransactionSuccess,
)

if TYPE_CHECKING:
    from web3.contract import Contract
    from web3.contract.contract import ContractFunction

_T = TypeVar("_T")

# What an exit (merge, reduce, redeem) sends without an authorization. The Gateway only checks one on an
# exit while `signatureRequired()` is on, so this lets a holder exit while the authorizer is switched off.
_EMPTY_GATEWAY_AUTHORIZATION = GatewayAuthorization(
    valid_from="0", ref_block="0", nonce="0", signature="0x"
)


class PredictOrderBuilder:
    """
    Builds, signs and cancels orders on the Predict exchange, for markets whose category
    `protocol` is `PREDICT`, and runs the Gateway's position operations.

    Use the `make()` class method to create instances.
    """

    def __init__(
        self,
        chain_id: ChainId,
        addresses: PredictAddresses,
        generate_salt_fn: Callable[[], str],
        logger: Logger,
        signer: LocalAccount | None = None,
        predict_account: str | None = None,
        contracts: PredictContracts | None = None,
        web3: Web3 | None = None,
    ) -> None:
        self._chain_id = chain_id
        self._addresses = addresses
        self._generate_salt = generate_salt_fn
        self._logger = logger
        self._signer = signer
        self._predict_account = predict_account
        self._contracts = contracts
        self._web3 = web3
        # Contract-less legacy builder, for the order amounts and Predict account signing.
        self._legacy = OrderBuilder(
            chain_id=chain_id,
            precision=18,
            addresses=dataclasses.replace(
                ADDRESSES_BY_CHAIN_ID[chain_id], ECDSA_VALIDATOR=addresses.ECDSA_VALIDATOR
            ),
            generate_salt_fn=generate_salt_fn,
            logger=logger,
            signer=signer,
            predict_account=predict_account,
        )

    @overload
    @classmethod
    def make(
        cls,
        chain_id: ChainId,
        signer: None = None,
        options: PredictOrderBuilderOptions | None = None,
    ) -> PredictOrderBuilder: ...

    @overload
    @classmethod
    def make(
        cls,
        chain_id: ChainId,
        signer: LocalAccount | str,
        options: PredictOrderBuilderOptions | None = None,
    ) -> PredictOrderBuilder: ...

    @classmethod
    def make(
        cls,
        chain_id: ChainId,
        signer: LocalAccount | str | None = None,
        options: PredictOrderBuilderOptions | None = None,
    ) -> PredictOrderBuilder:
        """
        Without a signer, no contract functionality is available.

        Raises:
            PredictNotDeployedError: If the chain has no Predict addresses and none were passed.
            InvalidSignerError: If the signer does not own the `predict_account`.
        """
        opts = options or PredictOrderBuilderOptions()
        addresses = opts.addresses or PREDICT_ADDRESSES_BY_CHAIN_ID.get(chain_id)
        if addresses is None:
            raise PredictNotDeployedError(chain_id)

        contracts = None
        web3 = None
        signer_account = None

        if signer is not None:
            signer_account = Account.from_key(signer) if isinstance(signer, str) else signer

            web3 = Web3(Web3.HTTPProvider(opts.rpc_url or RPC_URLS_BY_CHAIN_ID[chain_id]))
            web3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
            contracts = make_predict_contracts(web3, addresses)

            if opts.predict_account:
                owner = contracts.ecdsa_validator.functions.ecdsaValidatorStorage(
                    opts.predict_account
                ).call()
                if owner != signer_account.address:
                    raise InvalidSignerError()

        return cls(
            chain_id=chain_id,
            addresses=addresses,
            generate_salt_fn=opts.generate_salt or generate_order_salt,
            logger=Logger(opts.log_level),
            signer=signer_account,
            predict_account=opts.predict_account,
            contracts=contracts,
            web3=web3,
        )

    @property
    def contracts(self) -> PredictContracts | None:
        return self._contracts

    def _require_contracts(self) -> PredictContracts:
        if not self._contracts:
            raise MissingSignerError()
        return self._contracts

    def _owner(self, address: str | None = None) -> str:
        """`address`, else the Predict account, else the signer."""
        owner = address or self._predict_account or (self._signer.address if self._signer else None)
        if not owner:
            raise MissingSignerError()
        return owner

    def _resolve_maker(self, maker: str | None) -> str:
        """The Predict account, the signer, or for a builder without a signer the given maker."""
        if self._predict_account:
            if maker and maker.lower() != self._predict_account.lower():
                self._logger.warn("When using a Predict account the maker is ignored.")
            return self._predict_account

        if self._signer:
            if maker and maker.lower() != self._signer.address.lower():
                raise MakerSignerMismatchError()
            return self._signer.address

        if not maker:
            raise MissingSignerError()
        return maker

    async def _send_async(self, target: Contract, call: ContractFunction) -> TransactionResult:
        """Sends a write directly, or through the Predict account's Kernel."""
        if not self._predict_account:
            return await self._handle_transaction_async(call)

        encoded = target.encode_abi(
            abi_element_identifier=call.abi_element_identifier, args=list(call.args)
        )
        calldata = (
            bytes.fromhex(target.address[2:])
            + (0).to_bytes(32, byteorder="big")
            + bytes.fromhex(encoded[2:])
        )
        assert self._web3 is not None
        kernel = make_contract(self._web3, self._predict_account, KERNEL_ABI)
        return await self._handle_transaction_async(
            kernel.functions.execute(bytes.fromhex(ZERO_HASH[2:]), calldata)
        )

    async def _handle_transaction_async(self, call: ContractFunction) -> TransactionResult:
        if not self._signer or not self._web3:
            raise MissingSignerError()

        try:
            estimated_gas = call.estimate_gas({"from": self._signer.address})
            tx = call.build_transaction(
                {
                    "from": self._signer.address,
                    "nonce": self._web3.eth.get_transaction_count(self._signer.address, "pending"),
                    "gas": (estimated_gas * 125) // 100,
                }
            )
            signed = self._signer.sign_transaction(cast("dict[str, Any]", tx))
            tx_hash = self._web3.eth.send_raw_transaction(signed.raw_transaction)
            receipt = self._web3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)

            if receipt["status"] == 1:
                return TransactionSuccess(success=True, receipt=receipt)
            return TransactionFail(success=False, receipt=receipt)
        except Exception as e:
            return TransactionFail(success=False, cause=e)

    def _run_async(self, coro: Coroutine[Any, Any, _T]) -> _T:
        try:
            asyncio.get_running_loop()
            raise RuntimeError(
                "Cannot call sync method from within an async context. "
                "Use the async variant (e.g., method_async) instead."
            )
        except RuntimeError as e:
            if "no running event loop" not in str(e):
                raise
        return asyncio.run(coro)

    @staticmethod
    def _to_exchange_order(order: PredictSignedOrder) -> tuple[Any, ...]:
        """The order as the exchange takes it: the signed fields and the signature, without the hash."""
        return (
            int(order.salt),
            Web3.to_checksum_address(order.maker),
            int(order.position_id),
            int(order.maker_amount),
            int(order.taker_amount),
            int(order.side),
            int(order.expiration),
            bytes.fromhex(order.builder[2:]),
            bytes.fromhex(order.signature[2:]),
        )

    # --- Orders ---

    def get_limit_order_amounts(self, data: LimitHelperInput) -> OrderAmounts:
        """Amounts for a LIMIT (GTD) order."""
        return self._legacy.get_limit_order_amounts(data)

    def get_market_order_amounts(
        self, data: MarketHelperInput | MarketHelperValueInput, book: Book
    ) -> OrderAmounts:
        """
        Amounts for a MARKET (IOC or FOK) order, from the order book.

        A buy's fee is charged on top of these amounts. Use `get_market_buy_amounts_with_fee` to
        keep it inside the value, or `get_max_market_buy_amounts` to spend a whole balance.
        """
        return self._legacy.get_market_order_amounts(data, book)

    def get_market_buy_amounts_with_fee(
        self, data: MarketHelperValueInput, book: Book, fees: PredictMarketFees
    ) -> PredictMarketBuyAmounts:
        """
        Amounts for a MARKET buy whose `value_wei` is the total to spend, fee included. It is the
        largest order whose `maker_amount` plus its estimated fee fits in `value_wei`. The fee is
        estimated at the book's current prices, so it can move by cents if the book does before
        the order fills.

        Order creation still requires `maker_amount + max_fee_wei`, which is more than
        `value_wei`. Use `get_max_market_buy_amounts` when the value is the whole balance.

        Raises:
            InvalidQuantityError: If what is left of `value_wei` after the fee is under the
                minimum order.
        """
        return self._largest_market_buy(
            data, book, fees, lambda buy: buy.maker_amount + buy.fee_wei <= data.value_wei
        )

    def get_max_market_buy_amounts(
        self,
        balance_wei: int,
        book: Book,
        fees: PredictMarketFees,
        slippage_bps: int = 0,
        is_min_amount_out: bool = False,
    ) -> PredictMarketBuyAmounts:
        """
        Amounts for the largest MARKET buy that `balance_wei` can place, so its `maker_amount`
        plus the most fee it can be charged fits in the balance. What it actually spends, fee
        included, comes out under the balance.

        Your open orders are not accounted for. Order creation also counts what your other open
        bids in the market reserve, so subtract that from `balance_wei`.

        Raises:
            InvalidQuantityError: If the balance cannot place the minimum order.
        """
        data = MarketHelperValueInput(
            side=Side.BUY,
            value_wei=balance_wei,
            slippage_bps=slippage_bps,
            is_min_amount_out=is_min_amount_out,
        )
        return self._largest_market_buy(
            data, book, fees, lambda buy: buy.maker_amount + buy.max_fee_wei <= balance_wei
        )

    def _largest_market_buy(
        self,
        data: MarketHelperValueInput,
        book: Book,
        fees: PredictMarketFees,
        fits: Callable[[PredictMarketBuyAmounts], bool],
    ) -> PredictMarketBuyAmounts:
        """
        The largest buy value, to the micro-USDT, from the 1 USDT minimum up to `data.value_wei`,
        whose amounts `fit`. Bisects, which holds because a larger value never signs less or pays
        less fee.
        """
        step_wei = 10**12

        def price(value_wei: int) -> PredictMarketBuyAmounts:
            amounts = self._legacy.get_market_order_amounts(
                dataclasses.replace(data, value_wei=value_wei), book
            )
            bid = PredictBidTerms(amounts.maker_amount, amounts.taker_amount, TimeInForce.IOC)
            return PredictMarketBuyAmounts(
                **dataclasses.asdict(amounts),
                fee_wei=get_predict_buy_fee(fees, book.asks, amounts.amount),
                max_fee_wei=get_predict_max_fee(fees, bid),
            )

        low = 10**18 // step_wei
        high = data.value_wei // step_wei
        if high < low or not fits(price(low * step_wei)):
            raise InvalidQuantityError()
        while low < high:
            mid = (low + high + 1) // 2
            if fits(price(mid * step_wei)):
                low = mid
            else:
                high = mid - 1
        return price(low * step_wei)

    def build_order(
        self, strategy: PredictOrderStrategy, data: BuildPredictOrderInput
    ) -> PredictOrder:
        """
        A LIMIT order defaults to the latest expiration the API accepts. A MARKET order expires in
        5 minutes.

        Raises:
            InvalidExpirationError: If `expires_at` is sooner than 2 minutes or later than 30 days.
            MakerSignerMismatchError: If `maker` is not the signer.
        """
        now = int(time.time())

        if strategy == PredictOrderStrategy.MARKET and data.expires_at:
            self._logger.warn("expiresAt for market orders is ignored.")

        if strategy == PredictOrderStrategy.MARKET:
            expiration = now + FIVE_MINUTES_SECONDS
        elif data.expires_at:
            expiration = int(data.expires_at.timestamp())
            if expiration < now + PREDICT_MIN_EXPIRATION_SECONDS:
                raise InvalidExpirationError(
                    "Invalid expiration. Must be at least "
                    f"{PREDICT_MIN_EXPIRATION_SECONDS} seconds in the future."
                )
            if expiration > now + PREDICT_MAX_EXPIRATION_SECONDS:
                raise InvalidExpirationError(
                    "Invalid expiration. Must be at most "
                    f"{PREDICT_MAX_EXPIRATION_SECONDS} seconds in the future."
                )
        else:
            expiration = now + PREDICT_MAX_EXPIRATION_SECONDS - PREDICT_EXPIRATION_MARGIN_SECONDS

        return PredictOrder(
            salt=str(data.salt or self._generate_salt()),
            maker=self._resolve_maker(data.maker),
            position_id=str(data.position_id),
            maker_amount=str(data.maker_amount),
            taker_amount=str(data.taker_amount),
            side=data.side,
            expiration=str(expiration),
            builder=data.builder or ZERO_HASH,
        )

    def build_typed_data(self, order: PredictOrder) -> EIP712TypedData:
        return EIP712TypedData(
            primary_type=PREDICT_ORDER_PRIMARY_TYPE,
            types={
                "EIP712Domain": EIP712_DOMAIN,
                PREDICT_ORDER_PRIMARY_TYPE: PREDICT_ORDER_STRUCTURE,
            },
            domain={
                "name": PREDICT_PROTOCOL_NAME,
                "version": PREDICT_PROTOCOL_VERSION,
                "chainId": int(self._chain_id),
                "verifyingContract": self._addresses.EXCHANGE,
            },
            message={
                "salt": int(order.salt),
                "maker": order.maker,
                "positionId": int(order.position_id),
                "makerAmount": int(order.maker_amount),
                "takerAmount": int(order.taker_amount),
                "side": int(order.side),
                "expiration": int(order.expiration),
                "builder": order.builder,
            },
        )

    @staticmethod
    def _structured(typed_data: EIP712TypedData) -> dict[str, Any]:
        return {
            "types": typed_data.types,
            "primaryType": typed_data.primary_type,
            "domain": typed_data.domain,
            "message": typed_data.message,
        }

    def build_typed_data_hash(self, typed_data: EIP712TypedData) -> str:
        """The order hash, as the exchange's `hashOrder` returns it."""
        try:
            encoded = encode_typed_data(full_message=self._structured(typed_data))
            return "0x" + _hash_eip191_message(encoded).hex()
        except Exception as e:
            raise FailedTypedDataEncoderError(e) from e

    def sign_typed_data_order(self, typed_data: EIP712TypedData) -> PredictSignedOrder:
        """A Predict account signs through its Kernel validator, which the exchange verifies via EIP-1271."""
        if not self._signer:
            raise MissingSignerError()

        message = typed_data.message
        hash_ = self.build_typed_data_hash(typed_data)

        try:
            if self._predict_account:
                signature = self.sign_predict_account_message({"raw": hash_})
            else:
                encoded = encode_typed_data(full_message=self._structured(typed_data))
                signature = "0x" + bytes(self._signer.sign_message(encoded).signature).hex()
        except Exception as e:
            raise FailedOrderSignError(e) from e

        return PredictSignedOrder(
            salt=str(message["salt"]),
            maker=str(message["maker"]),
            position_id=str(message["positionId"]),
            maker_amount=str(message["makerAmount"]),
            taker_amount=str(message["takerAmount"]),
            side=Side(int(str(message["side"]))),
            expiration=str(message["expiration"]),
            builder=str(message["builder"]),
            hash=hash_,
            signature=signature,
        )

    def sign_predict_account_message(self, message: str | dict[str, str]) -> str:
        return self._legacy.sign_predict_account_message(message)

    def build_create_order_body(
        self,
        order: PredictSignedOrder,
        amounts: OrderAmounts,
        options: PredictCreateOrderOptions,
    ) -> dict[str, Any]:
        """
        The JSON body for `POST /v2/orders`.

        Raises:
            InvalidPredictOrderOptionsError: If an option does not apply to the time in force.
        """
        price = options.price if options.price is not None else amounts.price_per_share
        body: dict[str, Any] = {
            "order": {
                "salt": order.salt,
                "maker": order.maker,
                "positionId": order.position_id,
                "makerAmount": order.maker_amount,
                "takerAmount": order.taker_amount,
                "side": int(order.side),
                "expiration": int(order.expiration),
                "signature": order.signature,
                "builder": order.builder,
                "hash": order.hash,
            },
            "price": str(price),
            "timeInForce": options.time_in_force.value,
            "selfTradePrevention": options.self_trade_prevention.value,
        }

        if options.time_in_force == TimeInForce.GTD:
            if options.reserved_balance_policy is not None:
                raise InvalidPredictOrderOptionsError(
                    "reserved_balance_policy only applies to IOC and FOK orders."
                )
            body["isPostOnly"] = bool(options.is_post_only)
        else:
            if options.is_post_only is not None:
                raise InvalidPredictOrderOptionsError("is_post_only only applies to GTD orders.")
            body["slippageBps"] = int(amounts.slippage_bps)
            body["isMinAmountOut"] = amounts.is_min_amount_out
            if options.reserved_balance_policy is not None:
                body["reservedBalancePolicy"] = options.reserved_balance_policy.value

        return body

    # --- Reads ---

    async def balance_of_async(self, address: str | None = None) -> int:
        """USDT balance of the connected account, or of `address`."""
        result: int = (
            self._require_contracts().usdt.functions.balanceOf(self._owner(address)).call()
        )
        return result

    def balance_of(self, address: str | None = None) -> int:
        return self._run_async(self.balance_of_async(address))

    async def position_balance_of_async(
        self, position_id: str | int, address: str | None = None
    ) -> int:
        contract = self._require_contracts().position
        result: int = contract.functions.balanceOf(self._owner(address), int(position_id)).call()
        return result

    def position_balance_of(self, position_id: str | int, address: str | None = None) -> int:
        return self._run_async(self.position_balance_of_async(position_id, address))

    async def get_order_state_async(self, hash_: str) -> PredictOrderState:
        contract = self._require_contracts().exchange
        filled, signature_verified, cancelled_at, remaining = contract.functions.getOrderState(
            hash_
        ).call()
        return PredictOrderState(
            filled=filled,
            signature_verified=signature_verified,
            cancelled_at=cancelled_at,
            remaining=remaining,
        )

    def get_order_state(self, hash_: str) -> PredictOrderState:
        return self._run_async(self.get_order_state_async(hash_))

    async def validate_order_async(self, order: PredictSignedOrder) -> int:
        """The order's unfilled amount, or the exchange's revert if it would refuse to fill it."""
        contract = self._require_contracts().exchange
        result: int = contract.functions.validateOrder(self._to_exchange_order(order)).call()
        return result

    def validate_order(self, order: PredictSignedOrder) -> int:
        return self._run_async(self.validate_order_async(order))

    async def get_self_exclusion_async(self, address: str | None = None) -> int:
        """The block from which the account's self-exclusion is in effect, 0 if none."""
        contract = self._require_contracts().exchange
        result: int = contract.functions.getSelfExclusion(self._owner(address)).call()
        return result

    def get_self_exclusion(self, address: str | None = None) -> int:
        return self._run_async(self.get_self_exclusion_async(address))

    # --- Exchange writes ---

    async def cancel_orders_async(self, orders: list[PredictSignedOrder]) -> TransactionResult:
        """Cancels on-chain, effective after a block delay. Prefer `POST /v2/orders/remove`, which is immediate."""
        if not orders:
            return TransactionSuccess(success=True)
        exchange = self._require_contracts().exchange
        call = exchange.functions.cancelOrders([self._to_exchange_order(o) for o in orders])
        return await self._send_async(exchange, call)

    def cancel_orders(self, orders: list[PredictSignedOrder]) -> TransactionResult:
        return self._run_async(self.cancel_orders_async(orders))

    async def self_exclude_async(self) -> TransactionResult:
        """Blocks every order of the account from filling, effective after a block delay."""
        exchange = self._require_contracts().exchange
        return await self._send_async(exchange, exchange.functions.selfExclude())

    def self_exclude(self) -> TransactionResult:
        return self._run_async(self.self_exclude_async())

    async def cancel_self_exclusion_async(self) -> TransactionResult:
        exchange = self._require_contracts().exchange
        return await self._send_async(exchange, exchange.functions.cancelSelfExclusion())

    def cancel_self_exclusion(self) -> TransactionResult:
        return self._run_async(self.cancel_self_exclusion_async())

    # --- Gateway ---

    def _gateway(self) -> Contract:
        return self._require_contracts().gateway

    @staticmethod
    def _auth_payload(auth: GatewayAuthorization) -> tuple[int, int, int, bytes]:
        return (
            int(auth.valid_from),
            int(auth.ref_block),
            int(auth.nonce),
            bytes.fromhex(auth.signature[2:]),
        )

    async def _gateway_async(
        self, fn: Any, id_: str | int, amount: int, auth: GatewayAuthorization
    ) -> TransactionResult:
        return await self._send_async(
            self._gateway(), fn(int(id_), amount, self._auth_payload(auth))
        )

    async def split_async(
        self, condition_id: str | int, amount: int, auth: GatewayAuthorization
    ) -> TransactionResult:
        """Locks `amount` collateral into a YES and a NO of the condition."""
        return await self._gateway_async(
            self._gateway().functions.split, condition_id, amount, auth
        )

    def split(
        self, condition_id: str | int, amount: int, auth: GatewayAuthorization
    ) -> TransactionResult:
        return self._run_async(self.split_async(condition_id, amount, auth))

    async def merge_async(
        self,
        condition_id: str | int,
        amount: int,
        auth: GatewayAuthorization = _EMPTY_GATEWAY_AUTHORIZATION,
    ) -> TransactionResult:
        """Burns `amount` YES and NO of the condition for `amount` collateral. Leave out `auth` only while the Gateway's `signatureRequired()` is off."""
        return await self._gateway_async(
            self._gateway().functions.merge, condition_id, amount, auth
        )

    def merge(
        self,
        condition_id: str | int,
        amount: int,
        auth: GatewayAuthorization = _EMPTY_GATEWAY_AUTHORIZATION,
    ) -> TransactionResult:
        return self._run_async(self.merge_async(condition_id, amount, auth))

    async def split_into_yes_set_async(
        self, category_id: str | int, amount: int, auth: GatewayAuthorization
    ) -> TransactionResult:
        """Locks `amount` collateral into one YES on every market of the category."""
        return await self._gateway_async(
            self._gateway().functions.splitIntoYesSet, category_id, amount, auth
        )

    def split_into_yes_set(
        self, category_id: str | int, amount: int, auth: GatewayAuthorization
    ) -> TransactionResult:
        return self._run_async(self.split_into_yes_set_async(category_id, amount, auth))

    async def merge_yes_set_async(
        self,
        category_id: str | int,
        amount: int,
        auth: GatewayAuthorization = _EMPTY_GATEWAY_AUTHORIZATION,
    ) -> TransactionResult:
        """Burns one YES on every market of the category, per unit of `amount`, for `amount` collateral. Leave out `auth` only while the Gateway's `signatureRequired()` is off."""
        return await self._gateway_async(
            self._gateway().functions.mergeYesSet, category_id, amount, auth
        )

    def merge_yes_set(
        self,
        category_id: str | int,
        amount: int,
        auth: GatewayAuthorization = _EMPTY_GATEWAY_AUTHORIZATION,
    ) -> TransactionResult:
        return self._run_async(self.merge_yes_set_async(category_id, amount, auth))

    async def split_into_no_set_async(
        self, category_id: str | int, amount: int, auth: GatewayAuthorization
    ) -> TransactionResult:
        """Locks `cardinality * amount` collateral into `amount` NO on every market of the category."""
        return await self._gateway_async(
            self._gateway().functions.splitIntoNoSet, category_id, amount, auth
        )

    def split_into_no_set(
        self, category_id: str | int, amount: int, auth: GatewayAuthorization
    ) -> TransactionResult:
        return self._run_async(self.split_into_no_set_async(category_id, amount, auth))

    async def merge_no_set_async(
        self,
        category_id: str | int,
        amount: int,
        auth: GatewayAuthorization = _EMPTY_GATEWAY_AUTHORIZATION,
    ) -> TransactionResult:
        """Burns `amount` NO on every market of the category for `cardinality * amount` collateral. Leave out `auth` only while the Gateway's `signatureRequired()` is off."""
        return await self._gateway_async(
            self._gateway().functions.mergeNoSet, category_id, amount, auth
        )

    def merge_no_set(
        self,
        category_id: str | int,
        amount: int,
        auth: GatewayAuthorization = _EMPTY_GATEWAY_AUTHORIZATION,
    ) -> TransactionResult:
        return self._run_async(self.merge_no_set_async(category_id, amount, auth))

    async def convert_no_async(
        self, position_id: str | int, amount: int, auth: GatewayAuthorization
    ) -> TransactionResult:
        """Converts `amount` of a NO position into a YES on every other market of its category."""
        return await self._gateway_async(
            self._gateway().functions.convertNo, position_id, amount, auth
        )

    def convert_no(
        self, position_id: str | int, amount: int, auth: GatewayAuthorization
    ) -> TransactionResult:
        return self._run_async(self.convert_no_async(position_id, amount, auth))

    async def reduce_async(
        self,
        stack_position_id: str | int,
        amount: int,
        auth: GatewayAuthorization = _EMPTY_GATEWAY_AUTHORIZATION,
    ) -> TransactionResult:
        """Settles `amount` of a stack position against its resolved picks. Leave out `auth` only while the Gateway's `signatureRequired()` is off."""
        return await self._gateway_async(
            self._gateway().functions.reduce, stack_position_id, amount, auth
        )

    def reduce(
        self,
        stack_position_id: str | int,
        amount: int,
        auth: GatewayAuthorization = _EMPTY_GATEWAY_AUTHORIZATION,
    ) -> TransactionResult:
        return self._run_async(self.reduce_async(stack_position_id, amount, auth))

    async def redeem_async(
        self,
        redemptions: list[PredictRedemption],
        auth: GatewayAuthorization = _EMPTY_GATEWAY_AUTHORIZATION,
    ) -> TransactionResult:
        """
        Redeems resolved positions, across engines, in one transaction. The authorization is for the batches of
        `group_redemptions(redemptions)`. Leave out `auth` only while the Gateway's `signatureRequired()` is off.
        """
        if not redemptions:
            return TransactionSuccess(success=True)

        batches = group_redemptions(redemptions)
        gateway = self._gateway()
        return await self._send_async(
            gateway,
            gateway.functions.redeem(
                batches.position_ids, batches.amounts, self._auth_payload(auth)
            ),
        )

    def redeem(
        self,
        redemptions: list[PredictRedemption],
        auth: GatewayAuthorization = _EMPTY_GATEWAY_AUTHORIZATION,
    ) -> TransactionResult:
        return self._run_async(self.redeem_async(redemptions, auth))

    # --- Approvals ---

    def get_approval_steps(self, scope: PredictApprovalScope) -> list[ApprovalStep]:
        """
        A BUY needs a collateral allowance to the exchange, and a split one to the Gateway. Nothing
        else needs an approval: the exchange and the engines move positions by a privilege of their own.
        """
        if scope.operation == PredictApprovalOperation.TRADE:
            return [] if scope.side == Side.SELL else [self._exchange_allowance_step()]
        if scope.operation == PredictApprovalOperation.SPLIT:
            return [self._gateway_allowance_step()]
        return []

    def get_all_approval_steps(self) -> list[ApprovalStep]:
        return [self._exchange_allowance_step(), self._gateway_allowance_step()]

    def _exchange_allowance_step(self) -> ApprovalStep:
        return ApprovalStep(
            id=PREDICT_EXCHANGE_ALLOWANCE_STEP_ID,
            type=PREDICT_ERC20_ALLOWANCE,
            spender=self._addresses.EXCHANGE,
            token=self._addresses.USDT,
            **PREDICT_EXCHANGE_ALLOWANCE_STEP_COPY,
        )

    def _gateway_allowance_step(self) -> ApprovalStep:
        return ApprovalStep(
            id=PREDICT_GATEWAY_ALLOWANCE_STEP_ID,
            type=PREDICT_ERC20_ALLOWANCE,
            spender=self._addresses.GATEWAY,
            token=self._addresses.USDT,
            **PREDICT_GATEWAY_ALLOWANCE_STEP_COPY,
        )

    def _check_step(self, step: ApprovalStep) -> None:
        spenders = {self._addresses.EXCHANGE.lower(), self._addresses.GATEWAY.lower()}
        if step.type != PREDICT_ERC20_ALLOWANCE or step.spender.lower() not in spenders:
            raise ValueError(f"Unsupported Predict approval: {step.id}")

    async def check_approval_async(self, step: ApprovalStep) -> bool:
        self._check_step(step)
        usdt = self._require_contracts().usdt
        allowance: int = usdt.functions.allowance(self._owner(), step.spender).call()
        return allowance >= MAX_INT256

    def check_approval(self, step: ApprovalStep) -> bool:
        return self._run_async(self.check_approval_async(step))

    async def check_approvals_async(self, steps: list[ApprovalStep]) -> list[ApprovalCheck]:
        return [
            ApprovalCheck(step=step, satisfied=await self.check_approval_async(step))
            for step in steps
        ]

    def check_approvals(self, steps: list[ApprovalStep]) -> list[ApprovalCheck]:
        return self._run_async(self.check_approvals_async(steps))

    async def set_approval_async(
        self, step: ApprovalStep, *, approved: bool = True, amount: int = MAX_UINT256
    ) -> TransactionResult:
        """`approved=False` revokes by setting the allowance to 0."""
        self._check_step(step)
        usdt = self._require_contracts().usdt
        call = usdt.functions.approve(step.spender, amount if approved else 0)
        return await self._send_async(usdt, call)

    def set_approval(
        self, step: ApprovalStep, *, approved: bool = True, amount: int = MAX_UINT256
    ) -> TransactionResult:
        return self._run_async(self.set_approval_async(step, approved=approved, amount=amount))

    async def run_approvals_async(
        self,
        steps: list[ApprovalStep],
        *,
        skip_satisfied: bool = True,
        stop_on_error: bool = True,
        on_progress: Callable[[ApprovalProgress], None] | None = None,
    ) -> ApprovalRunReport:
        """Runs the steps in order, skipping satisfied ones and stopping on the first failure by default."""
        seen: set[str] = set()
        unique_steps: list[ApprovalStep] = []
        for step in steps:
            if step.id not in seen:
                seen.add(step.id)
                unique_steps.append(step)

        results: list[ApprovalStepResult] = []
        success = True

        for step in unique_steps:
            if skip_satisfied:
                if on_progress:
                    on_progress(ApprovalProgress(step=step, status=PREDICT_APPROVAL_CHECKING))
                # a failed pre-check falls through to the send rather than aborting the run.
                try:
                    already_satisfied = await self.check_approval_async(step)
                except Exception:
                    already_satisfied = False
                if already_satisfied:
                    if on_progress:
                        on_progress(ApprovalProgress(step=step, status=PREDICT_APPROVAL_SKIPPED))
                    results.append(ApprovalStepResult(step=step, status=PREDICT_APPROVAL_SKIPPED))
                    continue

            if on_progress:
                on_progress(ApprovalProgress(step=step, status=PREDICT_APPROVAL_SUBMITTING))
            transaction = await self.set_approval_async(step)
            status: Literal["confirmed", "failed"] = (
                PREDICT_APPROVAL_CONFIRMED if transaction.success else PREDICT_APPROVAL_FAILED
            )
            if on_progress:
                on_progress(ApprovalProgress(step=step, status=status, transaction=transaction))
            results.append(ApprovalStepResult(step=step, status=status, transaction=transaction))

            if not transaction.success:
                success = False
                if stop_on_error:
                    break

        return ApprovalRunReport(success=success, steps=results)

    def run_approvals(
        self,
        steps: list[ApprovalStep],
        *,
        skip_satisfied: bool = True,
        stop_on_error: bool = True,
        on_progress: Callable[[ApprovalProgress], None] | None = None,
    ) -> ApprovalRunReport:
        return self._run_async(
            self.run_approvals_async(
                steps,
                skip_satisfied=skip_satisfied,
                stop_on_error=stop_on_error,
                on_progress=on_progress,
            )
        )


def make_predict_contracts(web3: Web3, addresses: PredictAddresses) -> PredictContracts:
    return PredictContracts(
        exchange=make_contract(web3, addresses.EXCHANGE, PREDICT_EXCHANGE_ABI),
        position=make_contract(web3, addresses.POSITION, PREDICT_POSITION_ABI),
        gateway=make_contract(web3, addresses.GATEWAY, PREDICT_GATEWAY_ABI),
        usdt=make_contract(web3, addresses.USDT, ERC20_ABI),
        ecdsa_validator=make_contract(web3, addresses.ECDSA_VALIDATOR, ECDSA_VALIDATOR_ABI),
    )
