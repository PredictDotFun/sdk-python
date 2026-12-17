"""Position id helpers for the Predict exchange."""

from __future__ import annotations

from predict_sdk.predict.types import PredictRedemption, PredictRedemptionBatches


def get_condition_id(position_id: str | int) -> int:
    """The condition (market) of a position: `position_id` without its outcome byte."""
    return int(position_id) >> 8


def get_category_id(position_id: str | int) -> int:
    """The category of a position: `position_id` without its ordinal and outcome bytes."""
    return int(position_id) >> 16


def get_engine_id(position_id: str | int) -> int:
    """The engine that manages a position."""
    return (int(position_id) >> 240) & 0xFF


def group_redemptions(redemptions: list[PredictRedemption]) -> PredictRedemptionBatches:
    """
    Groups redemptions into the Gateway's batches, one per engine, in order of first appearance. Request a redemption
    authorization for exactly this grouping: the same positions grouped differently are a different redemption.
    """
    batches: dict[int, list[PredictRedemption]] = {}
    for redemption in redemptions:
        batches.setdefault(get_engine_id(redemption.position_id), []).append(redemption)

    return PredictRedemptionBatches(
        position_ids=[[int(r.position_id) for r in batch] for batch in batches.values()],
        amounts=[[r.amount for r in batch] for batch in batches.values()],
    )
