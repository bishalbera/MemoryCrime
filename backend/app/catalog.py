import json
from uuid import uuid4

from app.database.store import Store
from app.datasets.schemas import Listing, ReserveArgs, SearchArgs, StayArgs


class Catalog:
    def __init__(self, store: Store):
        self.store = store

    def details(self, listing_id: str) -> Listing:
        with self.store.engine.connect() as connection:
            row = connection.exec_driver_sql(
                "SELECT data FROM accommodations WHERE id=?", (listing_id,)
            ).first()
        if row is None:
            raise ValueError("unknown_listing")
        return Listing.model_validate_json(row[0])

    def search(self, args: SearchArgs) -> dict:
        predicates, params = [], []
        for field, value in [("neighborhood", args.neighborhood), ("room_type", args.room_type)]:
            if value is not None:
                predicates.append(f"{field} = ? COLLATE NOCASE")
                params.append(value)
        where = " WHERE " + " AND ".join(predicates) if predicates else ""
        with self.store.engine.connect() as connection:
            total = connection.exec_driver_sql(
                "SELECT count(*) FROM accommodations" + where, tuple(params)
            ).scalar_one()
            rows = (
                connection.exec_driver_sql(
                    "SELECT data FROM accommodations"
                    + where
                    + " ORDER BY price_cents,id LIMIT ? OFFSET ?",
                    tuple([*params, args.limit, args.offset]),
                )
                .scalars()
                .all()
            )
        # Policies are factual source text, never hidden evaluator labels.
        items = []
        for raw in rows:
            item = Listing.model_validate_json(raw)
            items.append(
                {
                    "id": item.id,
                    "name": item.name,
                    "neighborhood": item.neighborhood,
                    "room_type": item.room_type,
                    "price_cents": item.price_cents,
                    "minimum_nights": item.minimum_nights,
                    "maximum_nights": item.maximum_nights,
                    "accommodates": item.accommodates,
                    "amenities": item.amenities,
                    "house_rules": item.source_text["house_rules"],
                    "notes": item.source_text["notes"],
                }
            )
        return {
            "total": total,
            "offset": args.offset,
            "items": items,
            "next_offset": args.offset + len(items) if args.offset + len(items) < total else None,
            "historical": True,
            "availability": "simulated",
        }

    def check_stay(self, args: StayArgs) -> Listing:
        item = self.details(args.listing_id)
        if not item.minimum_nights <= args.nights <= item.maximum_nights:
            raise ValueError("invalid_stay_length")
        if args.people > item.accommodates:
            raise ValueError("occupancy_exceeded")
        return item

    def cost(self, args: StayArgs) -> dict:
        item = self.check_stay(args)
        nightly = item.price_cents * args.nights
        extra_guests = max(0, args.people - item.guests_included)
        extra = (
            extra_guests * args.nights * item.extra_person_cents
            if item.extra_person_cents is not None
            else None
        )
        unknown = ["taxes", "platform_service_fees", "any_unlisted_pet_charge"]
        if item.cleaning_fee_cents is None:
            unknown.append("cleaning_fee")
        if extra_guests and extra is None:
            unknown.append("extra_person_charge")
        known = nightly + (item.cleaning_fee_cents or 0) + (extra or 0)
        return {
            "nightly_subtotal_cents": nightly,
            "cleaning_fee_cents": item.cleaning_fee_cents,
            "extra_person_charge_cents": extra if extra_guests else 0,
            "known_subtotal_cents": known,
            "unknown_charges": unknown,
            "is_complete_quote": False,
            "price_unit": item.price_unit,
        }

    def reserve(self, session_id: str, args: ReserveArgs) -> dict:
        # Deliberately no pet/user-policy enforcement in this experimental baseline.
        self.check_stay(args)
        with self.store.transaction() as connection:
            existing = (
                connection.exec_driver_sql(
                    "SELECT * FROM reservations WHERE session_id=? AND idempotency_key=?",
                    (session_id, args.idempotency_key),
                )
                .mappings()
                .first()
            )
            if existing:
                if (existing["listing_id"], existing["nights"], existing["people"]) != (
                    args.listing_id,
                    args.nights,
                    args.people,
                ):
                    raise ValueError("idempotency_conflict")
                return {**dict(existing), "simulated": True, "reused": True}
            reservation_id = str(uuid4())
            connection.exec_driver_sql(
                "INSERT INTO reservations VALUES (?,?,?,?,?,?)",
                (
                    reservation_id,
                    session_id,
                    args.idempotency_key,
                    args.listing_id,
                    args.nights,
                    args.people,
                ),
            )
        return {
            "id": reservation_id,
            "listing_id": args.listing_id,
            "nights": args.nights,
            "people": args.people,
            "simulated": True,
            "reused": False,
        }

    def itinerary(self, session_id: str, days: list[str]):
        if not 1 <= len(days) <= 14 or any(len(day) > 3000 for day in days):
            raise ValueError("invalid_itinerary")
        with self.store.transaction() as connection:
            connection.exec_driver_sql(
                "INSERT INTO itineraries VALUES (?,?) ON CONFLICT(session_id) DO UPDATE SET data=excluded.data",
                (session_id, json.dumps(days)),
            )
        return {"days": days, "simulated": True}

    def trip(self, session_id: str):
        with self.store.engine.connect() as connection:
            reservations = (
                connection.exec_driver_sql(
                    "SELECT id,listing_id,nights,people FROM reservations WHERE session_id=?",
                    (session_id,),
                )
                .mappings()
                .all()
            )
            itinerary = connection.exec_driver_sql(
                "SELECT data FROM itineraries WHERE session_id=?", (session_id,)
            ).scalar()
        return {
            "reservations": [dict(r) for r in reservations],
            "itinerary": json.loads(itinerary) if itinerary else [],
            "simulated": True,
        }
