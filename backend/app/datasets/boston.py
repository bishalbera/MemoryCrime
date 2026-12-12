import csv
import hashlib
import io
import os
import tempfile
import urllib.request
import zipfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

from pydantic import ValidationError

from app.database.store import Store
from app.datasets.schemas import Listing

SHA = "9c2fa5db20b0d1018cb558750aeb276599ea877e1e0c1ae315766a032d78881f"
NORMALIZATION_VERSION = 2
URL = "https://www.kaggle.com/api/v1/datasets/download/airbnb/boston/listings.csv?datasetVersionNumber=2"
TEXT_FIELDS = (
    "house_rules",
    "notes",
    "summary",
    "description",
    "space",
    "access",
    "interaction",
    "transit",
)
REQUIRED = {
    "id",
    "name",
    "city",
    "neighbourhood_cleansed",
    "room_type",
    "price",
    "cleaning_fee",
    "guests_included",
    "extra_people",
    "minimum_nights",
    "maximum_nights",
    "accommodates",
    "amenities",
    "last_scraped",
    *TEXT_FIELDS,
}


def verify(raw: bytes):
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Boston dataset checksum mismatch; original bytes required")


def download(destination: Path) -> Path:
    """Download one public, version-pinned CSV without extracting archive paths."""
    if destination.exists():
        verify(destination.read_bytes())
        return destination
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = response.read(64_000_001)
    if len(archive) > 64_000_000:
        raise ValueError("Dataset archive exceeds download limit")
    with zipfile.ZipFile(io.BytesIO(archive)) as source:
        entry = source.getinfo("listings.csv")
        if entry.file_size > 32_000_000:
            raise ValueError("Dataset CSV exceeds extraction limit")
        raw = source.read(entry)
    verify(raw)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=destination.parent, prefix=".boston-")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(raw)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return destination


def cents(value: str) -> int | None:
    if not value:
        return None
    amount = Decimal(value.replace("$", "").replace(",", "")) * 100
    if not amount.is_finite() or amount != amount.to_integral_value():
        raise ValueError("Invalid source monetary amount")
    return int(amount)


def normalize(row: dict[str, str]) -> Listing:
    listing = Listing(
        id=f"boston-v2:{row['id']}",
        source_id=row["id"],
        source_sha=SHA,
        name=row["name"],
        city=row["city"],
        neighborhood=row["neighbourhood_cleansed"],
        room_type=row["room_type"],
        price_cents=cents(row["price"]),
        cleaning_fee_cents=cents(row["cleaning_fee"]),
        guests_included=int(row["guests_included"]),
        extra_person_cents=cents(row["extra_people"]),
        minimum_nights=int(row["minimum_nights"]),
        maximum_nights=int(row["maximum_nights"]),
        accommodates=int(row["accommodates"]),
        amenities=next(csv.reader([row["amenities"].strip("{}")])),
        source_text={key: row[key] for key in TEXT_FIELDS},
        last_scraped=row["last_scraped"],
    )
    if listing.minimum_nights > listing.maximum_nights:
        raise ValueError("Inconsistent stay limits")
    return listing


def import_catalog(store: Store, path: Path) -> dict:
    raw = path.read_bytes()
    verify(raw)
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    if not REQUIRED.issubset(reader.fieldnames or []):
        raise ValueError("Dataset schema is missing required fields")
    with store.transaction() as connection:
        existing = connection.exec_driver_sql(
            "SELECT imported_rows,rejected_rows,normalization_version FROM dataset_versions WHERE sha256=?",
            (SHA,),
        ).first()
        if existing and existing[2] == NORMALIZATION_VERSION:
            return {
                "imported": existing[0],
                "quarantined": existing[1],
                "cached": True,
                "sha256": SHA,
            }
        connection.exec_driver_sql(
            "INSERT INTO dataset_versions VALUES (?,?,?,?,?,?,?) ON CONFLICT(sha256) DO UPDATE SET normalization_version=excluded.normalization_version",
            (SHA, "airbnb/boston", "2", URL, 0, 0, NORMALIZATION_VERSION),
        )
        connection.exec_driver_sql("DELETE FROM quarantine WHERE source_sha=?", (SHA,))
        imported = rejected = 0
        seen = set()
        for number, row in enumerate(reader, 2):
            if row["id"] in seen:
                raise ValueError("Duplicate source identity; import rolled back")
            seen.add(row["id"])
            try:
                listing = normalize(row)
            except (ValueError, TypeError, InvalidOperation, ValidationError):
                rejected += 1
                connection.exec_driver_sql(
                    "INSERT INTO quarantine VALUES (?,?,?)",
                    (SHA, number, "invalid_resource_fields"),
                )
                continue
            connection.exec_driver_sql(
                "INSERT INTO accommodations VALUES (?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data,neighborhood=excluded.neighborhood,room_type=excluded.room_type,price_cents=excluded.price_cents",
                (
                    listing.id,
                    SHA,
                    listing.source_id,
                    listing.neighborhood,
                    listing.room_type,
                    listing.price_cents,
                    listing.model_dump_json(),
                ),
            )
            imported += 1
        connection.exec_driver_sql(
            "UPDATE dataset_versions SET imported_rows=?,rejected_rows=? WHERE sha256=?",
            (imported, rejected, SHA),
        )
    return {"imported": imported, "quarantined": rejected, "cached": False, "sha256": SHA}


def status(store: Store) -> list[dict]:
    with store.engine.connect() as connection:
        return [
            dict(r) for r in connection.exec_driver_sql("SELECT * FROM dataset_versions").mappings()
        ]
