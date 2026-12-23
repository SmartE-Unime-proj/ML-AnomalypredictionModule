"""Persist each bearing's calibration, rolling window and snapshot receipts in SQLite."""

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .inference import Predictor


class StateError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


class Store:
    def __init__(self, path, predictor: Predictor):
        self.path = Path(path)
        self.predictor = predictor
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            version = predictor.meta["model_sha256"]
            row = conn.execute("SELECT value FROM metadata WHERE key='model'").fetchone()
            if row and row[0] != version:
                raise RuntimeError("Use a separate state database for a different model")
            conn.execute("INSERT OR IGNORE INTO metadata VALUES ('model',?)", (version,))
            conn.execute(
                "CREATE TABLE IF NOT EXISTS devices (id TEXT PRIMARY KEY, state TEXT NOT NULL)"
            )
            conn.execute("""
                CREATE TABLE IF NOT EXISTS receipts (
                    device TEXT, timestamp TEXT, digest TEXT NOT NULL, response TEXT NOT NULL,
                    PRIMARY KEY(device, timestamp)
                )
            """)

    @contextmanager
    def connection(self):
        # SQLite's own context manager commits or rolls back but leaves the connection open.
        with closing(sqlite3.connect(self.path, timeout=30)) as conn, conn:
            yield conn

    def _advance(self, state: dict, timestamp: datetime, vector: list[float]) -> bool:
        """Advance one reading. Across a gap, retain only a completed calibration."""
        gap = False
        if state["last_timestamp"]:
            elapsed = (timestamp - datetime.fromisoformat(state["last_timestamp"])).total_seconds()
            if elapsed <= 0:
                raise StateError(409, "Out-of-order timestamp")
            gap = abs(elapsed - self.predictor.interval) > 1
            if gap:
                state["window"].clear()
                if len(state["reference"]) < self.predictor.calibration:
                    state["reference"].clear()

        if len(state["reference"]) < self.predictor.calibration:
            state["reference"].append(vector)
        state["window"] = (state["window"] + [vector])[-self.predictor.history :]
        state["total"] += 1
        state["last_timestamp"] = timestamp.isoformat()
        return gap

    def _result(self, device: str, state: dict, gap: bool) -> dict:
        result = dict(
            device_id=device,
            timestamp=state["last_timestamp"],
            model_version=self.predictor.meta["model_version"],
            ingestion="accepted",
            status="warming_up",
            accepted_snapshots=state["total"],
            history_count=len(state["window"]),
            history_required=self.predictor.history,
            calibration_count=len(state["reference"]),
            gap_detected=gap,
            prediction=None,
            late_life_probability=None,
            decision_threshold=self.predictor.threshold,
        )
        if len(state["window"]) == self.predictor.history:
            prediction = self.predictor.predict(state["reference"], state["window"])
            result.update(status="ready", **prediction)
        return result

    def ingest(self, device: str, timestamp: datetime, values: dict, publication=None) -> dict:
        """Commit the reading, receipt and any queued prediction in one transaction."""
        timestamp = timestamp.astimezone(timezone.utc)
        stamp = timestamp.isoformat()
        vector = [float(values[name]) for name in self.predictor.names]
        digest = hashlib.sha256(
            json.dumps(vector, allow_nan=False, separators=(",", ":")).encode()
        ).hexdigest()
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            receipt = conn.execute(
                "SELECT digest, response FROM receipts WHERE device=? AND timestamp=?",
                (device, stamp),
            ).fetchone()
            if receipt:
                if receipt[0] != digest:
                    raise StateError(409, "Conflicting features for an existing device timestamp")
                return {**json.loads(receipt[1]), "ingestion": "duplicate"}

            row = conn.execute("SELECT state FROM devices WHERE id=?", (device,)).fetchone()
            state = (
                json.loads(row[0])
                if row
                else dict(total=0, reference=[], window=[], last_timestamp=None)
            )
            gap = self._advance(state, timestamp, vector)
            result = self._result(device, state, gap)
            if publication:
                publication(conn, result)
            state["latest_response"] = result
            conn.execute(
                "INSERT OR REPLACE INTO devices VALUES (?,?)",
                (device, json.dumps(state, allow_nan=False)),
            )
            conn.execute(
                "INSERT INTO receipts VALUES (?,?,?,?)",
                (device, stamp, digest, json.dumps(result, allow_nan=False)),
            )
            return result

    def latest(self, device: str) -> dict:
        with self.connection() as conn:
            row = conn.execute("SELECT state FROM devices WHERE id=?", (device,)).fetchone()
        if not row:
            raise StateError(404, "Unknown device")
        return json.loads(row[0])["latest_response"]
