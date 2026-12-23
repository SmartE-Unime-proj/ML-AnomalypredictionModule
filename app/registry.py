"""SQLite board registrations and durable prediction deliveries."""

import hashlib
import json
import time
import uuid

from .s4t import publication
from .store import StateError, Store


class Registry:
    def __init__(self, store: Store):
        self.store = store
        with store.connection() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS twins (
                    id TEXT PRIMARY KEY, config TEXT NOT NULL, generation TEXT NOT NULL,
                    status TEXT NOT NULL, last_error TEXT, next_poll REAL NOT NULL DEFAULT 0,
                    failures INTEGER NOT NULL DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS publications (
                    id TEXT PRIMARY KEY, twin TEXT NOT NULL, payload TEXT NOT NULL,
                    created REAL NOT NULL, sent REAL, attempts INTEGER NOT NULL DEFAULT 0,
                    rejected INTEGER, correlation_id TEXT
                )
            """)
            # Upgrade the original 1.1 state volume in place.
            columns = {row[1] for row in conn.execute("PRAGMA table_info(publications)")}
            for name, kind in [("rejected", "INTEGER"), ("correlation_id", "TEXT")]:
                if name not in columns:
                    conn.execute(f"ALTER TABLE publications ADD COLUMN {name} {kind}")
            conn.execute("""
                CREATE INDEX IF NOT EXISTS board_deliveries ON publications(twin, sent, rejected)
            """)

    def register(self, config):
        with self.store.connection() as conn:
            created = conn.execute(
                """INSERT OR IGNORE INTO twins(id, config, generation, status)
                   VALUES (?, ?, ?, 'registered')""",
                (config.twin_id, config.model_dump_json(), uuid.uuid4().hex),
            )
            if not created.rowcount:
                raise StateError(409, "Twin already registered")

    def get(self, twin_id: str) -> dict:
        with self.store.connection() as conn:
            conn.execute("BEGIN")
            row = conn.execute(
                """SELECT twins.config, twins.status, twins.last_error, devices.state
                   FROM twins LEFT JOIN devices ON devices.id = 's4t:' || twins.id
                   WHERE twins.id = ?""",
                (twin_id,),
            ).fetchone()
            if row is None:
                raise StateError(404, "Unknown twin registration")
            pending, sent, rejected = conn.execute(
                """SELECT count(*) - count(sent) - count(rejected), count(sent), count(rejected)
                   FROM publications WHERE twin = ?""",
                (twin_id,),
            ).fetchone()
            latest = conn.execute(
                """SELECT correlation_id FROM publications WHERE twin = ? AND sent IS NOT NULL
                   ORDER BY sent DESC LIMIT 1""",
                (twin_id,),
            ).fetchone()
        config, status, error, state = row
        return {
            "config": json.loads(config),
            "device_id": "s4t:" + twin_id,
            "integration_status": status,
            "last_error": error,
            "pending_publications": pending,
            "published_results": sent,
            "rejected_publications": rejected,
            "last_correlation_id": latest[0] if latest else None,
            "latest_prediction": json.loads(state)["latest_response"] if state else None,
        }

    def ids(self):
        with self.store.connection() as conn:
            return [row[0] for row in conn.execute("SELECT id FROM twins ORDER BY id")]

    def update(self, config):
        with self.store.connection() as conn:
            conn.execute(
                "UPDATE twins SET config=?, next_poll=0 WHERE id=?",
                (config.model_dump_json(), config.twin_id),
            )

    def reset(self, twin_id, delete):
        with self.store.connection() as conn:
            device = "s4t:" + twin_id
            conn.execute("DELETE FROM devices WHERE id=?", (device,))
            conn.execute("DELETE FROM receipts WHERE device=?", (device,))
            conn.execute("DELETE FROM publications WHERE twin=?", (twin_id,))
            if delete:
                conn.execute("DELETE FROM twins WHERE id=?", (twin_id,))
            else:
                conn.execute(
                    """UPDATE twins SET generation=?, status='registered', last_error=NULL,
                       next_poll=0, failures=0 WHERE id=?""",
                    (uuid.uuid4().hex, twin_id),
                )

    def due(self, force):
        with self.store.connection() as conn:
            return conn.execute(
                """SELECT id, config, generation, failures FROM twins
                   WHERE ? OR next_poll <= ? ORDER BY next_poll, id""",
                (force, time.time()),
            ).fetchall()

    def schedule(self, twin_id, status, error, delay, failures):
        with self.store.connection() as conn:
            conn.execute(
                "UPDATE twins SET status=?, last_error=?, next_poll=?, failures=? WHERE id=?",
                (status, error, time.time() + delay, failures, twin_id),
            )

    @staticmethod
    def enqueue(conn, result, *, twin_id, generation):
        """Use the caller's transaction so a reading cannot commit without its publication."""
        identity = "|".join((twin_id, generation, result["timestamp"], result["model_version"]))
        key = hashlib.sha256(identity.encode()).hexdigest()
        payload = json.dumps(publication(result), allow_nan=False)
        conn.execute(
            "INSERT INTO publications(id, twin, payload, created) VALUES (?, ?, ?, ?)",
            (key, twin_id, payload, time.time()),
        )

    def pending(self, twin_id):
        with self.store.connection() as conn:
            return conn.execute(
                """SELECT id, payload FROM publications
                   WHERE twin=? AND sent IS NULL AND rejected IS NULL ORDER BY created, rowid""",
                (twin_id,),
            ).fetchall()

    def attempt(self, key):
        with self.store.connection() as conn:
            conn.execute("UPDATE publications SET attempts=attempts+1 WHERE id=?", (key,))

    def reject(self, key, status):
        with self.store.connection() as conn:
            conn.execute("UPDATE publications SET rejected=? WHERE id=?", (status, key))

    def acknowledge(self, key, correlation):
        with self.store.connection() as conn:
            conn.execute(
                "UPDATE publications SET sent=?, correlation_id=? WHERE id=?",
                (time.time(), correlation, key),
            )
