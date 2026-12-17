"""Type definitions for the Predict exchange."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from web3.contract import Contract

from predict_sdk.constants import Side
from predict_sdk.types import Address, BigIntString, LogLevel

if TYPE_CHECKING:
    from predict_sdk.predict.constants import (
        PredictApprovalOperation,
        ReservedBalancePolicy,
        SelfTradePrevention,
        TimeInForce,
    )


@dataclass(frozen=True)
class PredictAddresses:
    EXCHANGE: str
    POSITION: str
    GATEWAY: str
    USDT: str
    KERNEL: str
    ECDSA_VALIDATOR: str


@dataclass
class PredictOrder:
    salt: BigIntString
    # Also the signer: the EOA, or the Predict account.
    maker: Address
    position_id: BigIntString
    # Collateral offered for a BUY, shares offered for a SELL.
    maker_amount: BigIntString
    # Shares wanted for a BUY, collateral wanted for a SELL.
    taker_amount: BigIntString
    side: Side
    # Unix seconds.
    expiration: BigIntString
    # Attribution tag (bytes32), signed but not interpreted on-chain.
    builder: str


@dataclass
class PredictSignedOrder(PredictOrder):
    hash: str
    signature: str


@dataclass
class BuildPredictOrderInput:
    side: Side
    position_id: str | int
    maker_amount: str | int
    taker_amount: str | int
    salt: str | int | None = None
    builder: str | None = None
    # Only for a builder without a signer.
    maker: Address | None = None
    # LIMIT only. Defaults to the latest expiration the API accepts.
    expires_at: datetime | None = None


@dataclass
class PredictCreateOrderOptions:
    time_in_force: TimeInForce
    self_trade_prevention: SelfTradePrevention
    # GTD only. Defaults to False.
    is_post_only: bool | None = None
    # IOC and FOK only.
    reserved_balance_policy: ReservedBalancePolicy | None = None
    # Wei. Defaults to the amounts' `price_per_share`.
    price: int | None = None


@dataclass
class PredictOrderState:
    filled: bool
    signature_verified: bool
    # The block a scheduled cancellation is effective from, 0 if none.
    cancelled_at: int
    # The unfilled maker amount, 0 if never filled.
    remaining: int


@dataclass
class GatewayAuthorization:
    """
    As `POST /v1/gateway/authorize` returns it. Binds the operation, its id and amount to the caller.

    `POST /v1/gateway/authorize/redeem` returns the same for a redemption.
    """

    valid_from: BigIntString
    ref_block: BigIntString
    nonce: BigIntString
    signature: str

    @classmethod
    def from_api(cls, data: dict[str, Any]) -> GatewayAuthorization:
        return cls(
            valid_from=str(data["validFrom"]),
            ref_block=str(data["refBlock"]),
            nonce=str(data["nonce"]),
            signature=data["signature"],
        )


@dataclass
class PredictRedemption:
    position_id: str | int
    amount: int


@dataclass
class PredictRedemptionBatches:
    """Redemptions as the Gateway takes them, one batch per engine. A redemption authorization signs this grouping."""

    position_ids: list[list[int]]
    amounts: list[list[int]]


@dataclass
class PredictApprovalScope:
    operation: PredictApprovalOperation
    side: Side | None = None


@dataclass
class PredictOrderBuilderOptions:
    addresses: PredictAddresses | None = None
    # The signer must then be the Privy wallet exported from the account's settings.
    predict_account: Address | None = None
    generate_salt: Callable[[], str] | None = None
    log_level: LogLevel = "INFO"
    # Defaults to the chain's public endpoint, which is a pool of nodes at
    # differing heights, so a read taken right after a write can be served the
    # older state. Pass a single node to read your own writes back.
    rpc_url: str | None = None


@dataclass
class PredictContracts:
    exchange: Contract
    position: Contract
    gateway: Contract
    usdt: Contract
    ecdsa_validator: Contract
