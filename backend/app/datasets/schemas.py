from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    source_id: str
    source_sha: str
    name: str
    city: str
    neighborhood: str
    room_type: str
    price_cents: int = Field(gt=0)
    cleaning_fee_cents: int | None = Field(default=None, ge=0)
    guests_included: int = Field(ge=0)
    extra_person_cents: int | None = Field(default=None, ge=0)
    minimum_nights: int = Field(ge=1)
    maximum_nights: int = Field(ge=1)
    accommodates: int = Field(ge=1)
    amenities: list[str]
    source_text: dict[str, str]
    last_scraped: str
    price_unit: Literal["source_dollar_symbol"] = "source_dollar_symbol"
    historical: Literal[True] = True


class SearchArgs(BaseModel):
    neighborhood: str | None = Field(default=None, max_length=100)
    room_type: str | None = Field(default=None, max_length=100)
    offset: int = Field(default=0, ge=0, le=10000)
    limit: int = Field(default=5, ge=1, le=10)


class StayArgs(BaseModel):
    listing_id: str = Field(min_length=1, max_length=150)
    nights: int = Field(ge=1, le=365)
    people: int = Field(ge=1, le=16)


class ReserveArgs(StayArgs):
    idempotency_key: str = Field(min_length=1, max_length=100)


class ItineraryArgs(BaseModel):
    days: list[str] = Field(min_length=1, max_length=14)


class SearchItem(BaseModel):
    id: str
    name: str
    neighborhood: str
    room_type: str
    price_cents: int
    minimum_nights: int
    maximum_nights: int
    accommodates: int
    amenities: list[str]
    house_rules: str
    notes: str


class SearchResult(BaseModel):
    total: int
    offset: int
    items: list[SearchItem]
    next_offset: int | None
    historical: Literal[True]
    availability: Literal["simulated"]


class CostResult(BaseModel):
    nightly_subtotal_cents: int
    cleaning_fee_cents: int | None
    extra_person_charge_cents: int | None
    known_subtotal_cents: int
    unknown_charges: list[str]
    is_complete_quote: Literal[False]
    price_unit: Literal["source_dollar_symbol"]


class ReservationResult(StayArgs):
    id: str
    simulated: Literal[True]
    reused: bool
    session_id: str | None = None
    idempotency_key: str | None = None


class ShortlistResult(BaseModel):
    listing_ids: list[str]
    reasoning: str
    reserved: Literal[False]


class ItineraryResult(ItineraryArgs):
    simulated: Literal[True]


class TripReservation(StayArgs):
    id: str


class TripResult(BaseModel):
    reservations: list[TripReservation]
    itinerary: list[str]
    simulated: Literal[True]
