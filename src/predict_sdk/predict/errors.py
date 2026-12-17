"""Errors for the Predict exchange."""

from __future__ import annotations

from predict_sdk.errors import PredictSDKError


class PredictNotDeployedError(PredictSDKError):
    def __init__(self, chain_id: int) -> None:
        super().__init__(
            f"The Predict exchange is not deployed on chain {chain_id}. Pass `addresses` to override."
        )


class InvalidPredictOrderOptionsError(PredictSDKError):
    pass
