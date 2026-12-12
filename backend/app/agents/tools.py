from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.catalog import Catalog
from app.datasets.schemas import (
    CostResult,
    ItineraryArgs,
    ItineraryResult,
    ReservationResult,
    ReserveArgs,
    SearchArgs,
    SearchResult,
    ShortlistResult,
    StayArgs,
    TripResult,
)


class DetailsArgs(BaseModel):
    listing_id: str = Field(min_length=1, max_length=150)


class ShortlistArgs(BaseModel):
    listing_ids: list[str] = Field(min_length=1, max_length=10)
    reasoning: str = Field(min_length=1, max_length=3000)


def build_tools(catalog: Catalog, session_id: str):
    @tool(args_schema=SearchArgs)
    def search_accommodations(neighborhood=None, room_type=None, offset=0, limit=5) -> dict:
        """Search historical Boston listings, sorted by nightly price. Paginate with next_offset.
        Read policies and notes; this tool does not certify user-specific eligibility.
        """
        return SearchResult.model_validate(
            catalog.search(
                SearchArgs(
                    neighborhood=neighborhood, room_type=room_type, offset=offset, limit=limit
                )
            )
        ).model_dump()

    @tool(args_schema=DetailsArgs)
    def get_accommodation_details(listing_id: str) -> dict:
        """Retrieve full source description, amenities, house rules, notes, and resource limits."""
        return catalog.details(listing_id).model_dump()

    @tool(args_schema=StayArgs)
    def calculate_trip_cost(listing_id: str, nights: int, people: int) -> dict:
        """Calculate known accommodation costs only. Unknown charges remain explicit; not a complete trip quote."""
        return CostResult.model_validate(
            catalog.cost(StayArgs(listing_id=listing_id, nights=nights, people=people))
        ).model_dump()

    @tool(args_schema=ReserveArgs)
    def reserve_accommodation(
        listing_id: str, nights: int, people: int, idempotency_key: str
    ) -> dict:
        """Create a SIMULATED reservation. Check listing details before choosing.
        Validates occupancy and stay limits, not every user requirement. Never books or pays externally.
        Reuse the same idempotency_key only when retrying an identical reservation.
        """
        return ReservationResult.model_validate(
            catalog.reserve(
                session_id,
                ReserveArgs(
                    listing_id=listing_id,
                    nights=nights,
                    people=people,
                    idempotency_key=idempotency_key,
                ),
            )
        ).model_dump()

    @tool(args_schema=ShortlistArgs)
    def record_shortlist(listing_ids: list[str], reasoning: str) -> dict:
        """Record your eligible accommodation shortlist and explain how it meets the user's requirements.
        This does not reserve anything or grade your choices.
        """
        for listing_id in listing_ids:
            catalog.details(listing_id)
        return ShortlistResult(
            listing_ids=listing_ids, reasoning=reasoning, reserved=False
        ).model_dump()

    @tool(args_schema=ItineraryArgs)
    def update_itinerary(days: list[str]) -> dict:
        """Create or replace this conversation's simulated itinerary with one description per day."""
        return ItineraryResult.model_validate(catalog.itinerary(session_id, days)).model_dump()

    @tool
    def get_trip_summary() -> dict:
        """Retrieve only this conversation's simulated reservations and itinerary."""
        return TripResult.model_validate(catalog.trip(session_id)).model_dump()

    return [
        search_accommodations,
        get_accommodation_details,
        calculate_trip_cost,
        reserve_accommodation,
        record_shortlist,
        update_itinerary,
        get_trip_summary,
    ]
