"""Constants for the Predict exchange."""

from __future__ import annotations

from enum import Enum
from typing import Final, Literal

from predict_sdk.constants import ChainId
from predict_sdk.predict.types import PredictAddresses

PREDICT_PROTOCOL_NAME: Final[str] = "predict.fun Exchange"
PREDICT_PROTOCOL_VERSION: Final[str] = "1"
PREDICT_ORDER_PRIMARY_TYPE: Final[str] = "Order"

PREDICT_ORDER_STRUCTURE: Final[list[dict[str, str]]] = [
    {"name": "salt", "type": "uint256"},
    {"name": "maker", "type": "address"},
    {"name": "positionId", "type": "uint256"},
    {"name": "makerAmount", "type": "uint256"},
    {"name": "takerAmount", "type": "uint256"},
    {"name": "side", "type": "uint8"},
    {"name": "expiration", "type": "uint256"},
    {"name": "builder", "type": "bytes32"},
]

# The expiration window the API accepts.
PREDICT_MIN_EXPIRATION_SECONDS: Final[int] = 2 * 60
PREDICT_MAX_EXPIRATION_SECONDS: Final[int] = 30 * 24 * 60 * 60

# Keeps the default LIMIT expiration inside the window despite clock skew.
PREDICT_EXPIRATION_MARGIN_SECONDS: Final[int] = 5 * 60

PREDICT_ADDRESSES_BY_CHAIN_ID: Final[dict[ChainId, PredictAddresses]] = {
    ChainId.BNB_MAINNET: PredictAddresses(
        EXCHANGE="0x00000000009b45227835cf7dFfe6385d4EE937CC",
        POSITION="0x00000000000b18E1D8f3f0E671490cD0C727B19c",
        GATEWAY="0x00000000002617C0f2EFfe3a27B1C482f9c41090",
        USDT="0x55d398326f99059fF775485246999027B3197955",
        KERNEL="0xBAC849bB641841b44E965fB01A4Bf5F074f84b4D",
        ECDSA_VALIDATOR="0x845ADb2C711129d4f3966735eD98a9F09fC4cE57",
    ),
    ChainId.BNB_TESTNET: PredictAddresses(
        EXCHANGE="0x888888aE7C528E2Cff3118c9035AF526829Ddb5D",
        POSITION="0x888888679f1b49EfB69977d4B8a10a488F006086",
        GATEWAY="0x888888Cc78Dd186D233dc9A25E309B2acaBf9411",
        USDT="0xB32171ecD878607FFc4F8FC0bCcE6852BB3149E0",
        KERNEL="0xBAC849bB641841b44E965fB01A4Bf5F074f84b4D",
        ECDSA_VALIDATOR="0x845ADb2C711129d4f3966735eD98a9F09fC4cE57",
    ),
}


class PredictOrderStrategy(str, Enum):
    """`LIMIT` is posted as GTD, `MARKET` as IOC or FOK."""

    LIMIT = "LIMIT"
    MARKET = "MARKET"


class TimeInForce(str, Enum):
    GTD = "GTD"
    IOC = "IOC"
    FOK = "FOK"


class SelfTradePrevention(str, Enum):
    CANCEL_MAKER = "CANCEL_MAKER"
    CANCEL_TAKER = "CANCEL_TAKER"
    CANCEL_BOTH = "CANCEL_BOTH"


class ReservedBalancePolicy(str, Enum):
    REJECT_MARKET_ORDER = "REJECT_MARKET_ORDER"
    SKIP_RESERVED_BALANCE_CHECKS = "SKIP_RESERVED_BALANCE_CHECKS"


class PredictApprovalOperation(str, Enum):
    TRADE = "TRADE"
    SPLIT = "SPLIT"
    MERGE = "MERGE"
    REDEEM = "REDEEM"
    CONVERT = "CONVERT"


class GatewayOperation(str, Enum):
    """The `operation` of a `POST /v1/gateway/authorize` request."""

    SPLIT = "SPLIT"
    MERGE = "MERGE"
    SPLIT_YES_SET = "SPLIT_YES_SET"
    MERGE_YES_SET = "MERGE_YES_SET"
    SPLIT_NO_SET = "SPLIT_NO_SET"
    MERGE_NO_SET = "MERGE_NO_SET"
    CONVERT_NO = "CONVERT_NO"
    REDUCE = "REDUCE"


# Typed as the literals of the shared `ApprovalStepType` and `ApprovalStatus`.
PREDICT_ERC20_ALLOWANCE: Final[Literal["ERC20_ALLOWANCE"]] = "ERC20_ALLOWANCE"
PREDICT_APPROVAL_CHECKING: Final[Literal["checking"]] = "checking"
PREDICT_APPROVAL_SKIPPED: Final[Literal["skipped"]] = "skipped"
PREDICT_APPROVAL_SUBMITTING: Final[Literal["submitting"]] = "submitting"
PREDICT_APPROVAL_CONFIRMED: Final[Literal["confirmed"]] = "confirmed"
PREDICT_APPROVAL_FAILED: Final[Literal["failed"]] = "failed"

PREDICT_EXCHANGE_ALLOWANCE_STEP_ID: Final[str] = f"{PREDICT_ERC20_ALLOWANCE}:EXCHANGE"
PREDICT_EXCHANGE_ALLOWANCE_STEP_COPY: Final[dict[str, str]] = {
    "label": "Exchange Allowance",
    "description": "Grants the exchange permission to use your collateral to trade.",
}

PREDICT_GATEWAY_ALLOWANCE_STEP_ID: Final[str] = f"{PREDICT_ERC20_ALLOWANCE}:GATEWAY"
PREDICT_GATEWAY_ALLOWANCE_STEP_COPY: Final[dict[str, str]] = {
    "label": "Split Allowance",
    "description": "Grants permission to use your collateral to split positions.",
}
