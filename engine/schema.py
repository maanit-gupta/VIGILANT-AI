"""Canonical transaction schema and PDS item policy table.

Every stage of the engine (generate -> features -> rules -> model -> score -> evaluate)
reads and writes frames in this one shape. Nothing downstream should invent columns
that are not listed here or derived from them in ``engine.features``.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

# --------------------------------------------------------------------------------------
# Columns
# --------------------------------------------------------------------------------------

TRANSACTION_ID = "TransactionID"
SHOP_ID = "ShopID"
BENEFICIARY_ID = "BeneficiaryID"
TIMESTAMP = "Timestamp"
ITEM = "Item"
QUANTITY_KG = "Quantity_kg"
AMOUNT = "Amount"
DISTRICT = "District"
LAT = "Lat"
LON = "Lon"
FRAUD_TYPE = "fraud_type"  # optional ground-truth label (synthetic / audited data only)

REQUIRED_COLUMNS: tuple[str, ...] = (
    TRANSACTION_ID,
    SHOP_ID,
    BENEFICIARY_ID,
    TIMESTAMP,
    ITEM,
    QUANTITY_KG,
    AMOUNT,
    DISTRICT,
)
# Lat/Lon are nullable: a shop with no known coordinates is "unmapped", never randomised.
LOCATION_COLUMNS: tuple[str, ...] = (LAT, LON)
OPTIONAL_COLUMNS: tuple[str, ...] = (FRAUD_TYPE,)
CANONICAL_COLUMNS: tuple[str, ...] = REQUIRED_COLUMNS + LOCATION_COLUMNS + OPTIONAL_COLUMNS

DTYPES: dict[str, str] = {
    TRANSACTION_ID: "string",
    SHOP_ID: "string",
    BENEFICIARY_ID: "string",
    TIMESTAMP: "datetime64[ns]",
    ITEM: "category",
    QUANTITY_KG: "float64",
    AMOUNT: "float64",
    DISTRICT: "category",
    LAT: "float64",
    LON: "float64",
    FRAUD_TYPE: "category",
}


# --------------------------------------------------------------------------------------
# Labels
# --------------------------------------------------------------------------------------


class FraudType(str, Enum):
    """Ground-truth fraud profiles. ``NONE`` marks a legitimate transaction."""

    NONE = "none"
    VELOCITY = "velocity"  # burst of transactions at one shop in a short window
    HOARDING = "hoarding"  # quantity far above the monthly entitlement
    NIGHT = "night"  # sales outside permitted shop hours
    PRICE_INFLATION = "price_inflation"  # charged more than the PDS price per kg
    CARD_MISUSE = "card_misuse"  # one ration card used many times a day / across shops


FRAUD_TYPES: tuple[str, ...] = tuple(f.value for f in FraudType if f is not FraudType.NONE)


# --------------------------------------------------------------------------------------
# Item policy (entitlement & price table)
# --------------------------------------------------------------------------------------


class ItemPolicy(BaseModel):
    """Per-item policy used by rules (quota, price) and leakage (market - PDS gap)."""

    model_config = ConfigDict(frozen=True)

    item: str
    pds_price: float = Field(gt=0, description="Subsidised PDS price, INR per kg")
    market_price: float = Field(gt=0, description="Open-market retail price, INR per kg")
    monthly_quota_kg: float = Field(gt=0, description="Entitlement per ration card per month, kg")

    @property
    def price_gap(self) -> float:
        """INR lost per kg diverted to the open market."""
        return self.market_price - self.pds_price


# Assumed values for the synthetic demo, loosely based on NFSA / Delhi PDS scales.
# They are policy inputs, not measured data: change them here and every stage follows.
ITEM_POLICY: dict[str, ItemPolicy] = {
    p.item: p
    for p in (
        ItemPolicy(item="Rice", pds_price=3.0, market_price=40.0, monthly_quota_kg=20.0),
        ItemPolicy(item="Wheat", pds_price=2.0, market_price=32.0, monthly_quota_kg=15.0),
        ItemPolicy(item="Sugar", pds_price=13.5, market_price=45.0, monthly_quota_kg=2.0),
        ItemPolicy(item="Salt", pds_price=8.0, market_price=25.0, monthly_quota_kg=1.0),
    )
}
ITEMS: tuple[str, ...] = tuple(ITEM_POLICY)

# Permitted shop hours, [open, close) in local time. A sale outside them is a "night" sale.
SHOP_OPEN_HOUR = 8
SHOP_CLOSE_HOUR = 20


def policy_frame() -> pd.DataFrame:
    """Item policy as a DataFrame indexed by item (handy for vectorised joins)."""
    df = pd.DataFrame([p.model_dump() for p in ITEM_POLICY.values()]).set_index("item")
    df["price_gap"] = df["market_price"] - df["pds_price"]
    return df


# --------------------------------------------------------------------------------------
# Row model
# --------------------------------------------------------------------------------------


class Transaction(BaseModel):
    """One canonical PDS transaction. Used for API I/O and row-level upload validation."""

    model_config = ConfigDict(populate_by_name=True)

    TransactionID: str = Field(min_length=1)
    ShopID: str = Field(min_length=1)
    BeneficiaryID: str = Field(min_length=1)
    Timestamp: datetime
    Item: str
    Quantity_kg: float = Field(gt=0)
    Amount: float = Field(ge=0)
    District: str = Field(min_length=1)
    Lat: Optional[float] = Field(default=None, ge=-90, le=90)
    Lon: Optional[float] = Field(default=None, ge=-180, le=180)
    fraud_type: Optional[FraudType] = None

    @field_validator("Item")
    @classmethod
    def _known_item(cls, v: str) -> str:
        if v not in ITEM_POLICY:
            raise ValueError(f"unknown item {v!r}; expected one of {list(ITEMS)}")
        return v


# --------------------------------------------------------------------------------------
# Frame helpers
# --------------------------------------------------------------------------------------


def missing_columns(df: pd.DataFrame) -> list[str]:
    """Required columns absent from ``df`` (never backfilled)."""
    return [c for c in REQUIRED_COLUMNS if c not in df.columns]


def conform(df: pd.DataFrame) -> pd.DataFrame:
    """Return ``df`` with canonical column order and dtypes.

    Raises ``ValueError`` if required columns are missing. Location columns are added as
    NaN when absent (unmapped), and ``fraud_type`` is kept only if present.
    """
    missing = missing_columns(df)
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    out = df.copy()
    for c in LOCATION_COLUMNS:
        if c not in out.columns:
            out[c] = float("nan")
    cols = [c for c in CANONICAL_COLUMNS if c in out.columns]
    out = out[cols]
    for c in cols:
        if c == TIMESTAMP:
            out[c] = pd.to_datetime(out[c])
        else:
            out[c] = out[c].astype(DTYPES[c])
    return out
