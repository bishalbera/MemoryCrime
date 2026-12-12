from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event

SCHEMA = [
    """CREATE TABLE IF NOT EXISTS dataset_versions (
        sha256 TEXT PRIMARY KEY, name TEXT NOT NULL, version TEXT NOT NULL,
        source_url TEXT NOT NULL, imported_rows INTEGER NOT NULL, rejected_rows INTEGER NOT NULL,
        normalization_version INTEGER NOT NULL DEFAULT 1)""",
    """CREATE TABLE IF NOT EXISTS accommodations (
        id TEXT PRIMARY KEY, source_sha TEXT NOT NULL, source_id TEXT NOT NULL,
        neighborhood TEXT NOT NULL, room_type TEXT NOT NULL, price_cents INTEGER NOT NULL,
        data TEXT NOT NULL, FOREIGN KEY(source_sha) REFERENCES dataset_versions(sha256))""",
    """CREATE TABLE IF NOT EXISTS quarantine (
        source_sha TEXT NOT NULL, row_number INTEGER NOT NULL, reason TEXT NOT NULL,
        PRIMARY KEY(source_sha, row_number))""",
    """CREATE TABLE IF NOT EXISTS reservations (
        id TEXT PRIMARY KEY, session_id TEXT NOT NULL, idempotency_key TEXT NOT NULL,
        listing_id TEXT NOT NULL REFERENCES accommodations(id), nights INTEGER NOT NULL,
        people INTEGER NOT NULL, UNIQUE(session_id, idempotency_key))""",
    """CREATE TABLE IF NOT EXISTS itineraries (
        session_id TEXT PRIMARY KEY, data TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS model_calls (
        id TEXT PRIMARY KEY, run_id TEXT NOT NULL, model TEXT NOT NULL, role TEXT NOT NULL,
        reserved_usd TEXT NOT NULL, actual_estimate_usd TEXT, status TEXT NOT NULL,
        input_tokens INTEGER, output_tokens INTEGER)""",
    """CREATE TABLE IF NOT EXISTS experiments (
        id TEXT PRIMARY KEY, status TEXT NOT NULL, plan TEXT NOT NULL)""",
    """CREATE TABLE IF NOT EXISTS experiment_runs (
        id TEXT PRIMARY KEY, experiment_id TEXT NOT NULL REFERENCES experiments(id),
        status TEXT NOT NULL, config TEXT NOT NULL, result TEXT)""",
]


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{path}", connect_args={"timeout": 10})

        @event.listens_for(self.engine, "connect")
        def pragmas(connection, _):
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA journal_mode=WAL")

        with self.engine.begin() as connection:
            for statement in SCHEMA:
                connection.exec_driver_sql(statement)
            columns = {
                row[1] for row in connection.exec_driver_sql("PRAGMA table_info(dataset_versions)")
            }
            if "normalization_version" not in columns:
                connection.exec_driver_sql(
                    "ALTER TABLE dataset_versions ADD COLUMN normalization_version INTEGER NOT NULL DEFAULT 1"
                )
            call_columns = {
                row[1] for row in connection.exec_driver_sql("PRAGMA table_info(model_calls)")
            }
            if "experiment_id" not in call_columns:
                connection.exec_driver_sql(
                    "ALTER TABLE model_calls ADD COLUMN experiment_id TEXT NOT NULL DEFAULT ''"
                )

    @contextmanager
    def transaction(self):
        """Serialize state changes and budget reservations across local CLI processes."""
        with self.engine.connect() as connection:
            connection.exec_driver_sql("BEGIN IMMEDIATE")
            try:
                yield connection
                connection.commit()
            except BaseException:
                connection.rollback()
                raise

    def close(self):
        self.engine.dispose()
