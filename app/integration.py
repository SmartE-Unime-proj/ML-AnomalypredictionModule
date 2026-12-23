"""Single worker for registered boards and their transactional SQLite outbox."""

import json
import logging
import os
import secrets
import threading
from functools import partial
from typing import Literal, Optional

from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .registry import Registry
from .s4t import PREDICTION, STATUS, Client, RefusedPrediction, RemoteError, origin, publication
from .schemas import Snapshot, validate_snapshot
from .store import StateError

logger = logging.getLogger(__name__)


class TwinConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    twin_id: str = Field(
        pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
        description="Canonical board UUID without the s4t: prefix",
    )
    base_url: str = Field(description="Twin API origin pinned to the runtime profile")
    auth_ref: str = Field(min_length=1, max_length=100)
    poll_seconds: float = Field(default=5, ge=0.1, le=3600)
    enabled: bool = True
    status_path: Literal[STATUS] = STATUS
    prediction_path: Literal[PREDICTION] = PREDICTION
    timestamp_field: str = "reported.timestamp"
    feature_mapping: dict[str, str] = Field(default_factory=dict)

    @field_validator("base_url")
    @classmethod
    def url(cls, value):
        return origin(value)

    @field_validator("timestamp_field")
    @classmethod
    def reported(cls, path):
        if not path.startswith("reported.") or "" in path.split("."):
            raise ValueError("Measurement paths must be inside reported")
        return path

    @field_validator("feature_mapping")
    @classmethod
    def paths(cls, mapping):
        for path in mapping.values():
            cls.reported(path)
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("Each feature needs a distinct source")
        return mapping


class TwinPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: Optional[bool] = None
    poll_seconds: Optional[float] = Field(default=None, ge=0.1, le=3600)
    base_url: Optional[str] = None
    auth_ref: Optional[str] = None


def field(data: dict, path: str):
    for name in path.split("."):
        if not isinstance(data, dict) or name not in data:
            raise ValueError(f"Missing field {path}")
        data = data[name]
    return data


def read_snapshot(config: TwinConfig, source: dict, names: list[str]) -> Snapshot:
    if config.feature_mapping:
        features = {key: field(source, path) for key, path in config.feature_mapping.items()}
    else:
        features = field(source, "reported.features")
    snapshot = Snapshot(
        device_id="s4t:" + config.twin_id,
        timestamp=field(source, config.timestamp_field),
        features=features,
    )
    return validate_snapshot(snapshot, names)


def failure_code(error):
    if isinstance(error, RemoteError):
        return error.status
    if isinstance(error, HTTPException):
        return error.status_code
    if isinstance(error, StateError):
        return error.code
    if isinstance(error, ValueError):
        return 422
    return 500


class Integration:
    def __init__(self, store, transport=None, profiles=None):
        self.store = store
        self.registry = Registry(store)
        if profiles is None:
            profiles = json.loads(os.getenv("S4T_AUTH_PROFILES") or "{}")
        self.client = Client(profiles, transport)
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None

    def check_config(self, config: TwinConfig):
        profile = self.client.profiles.get(config.auth_ref)
        if not profile or profile.base_url != config.base_url:
            raise HTTPException(422, "Unknown profile or Twin API origin")
        if config.feature_mapping and set(config.feature_mapping) != set(
            self.store.predictor.names
        ):
            raise HTTPException(422, "Map exactly the 33 model features")

    def register(self, config: TwinConfig):
        self.check_config(config)
        with self.lock:
            self.registry.register(config)
            return self.get(config.twin_id)

    def get(self, twin_id):
        return self.registry.get(twin_id)

    def list(self):
        with self.lock:
            return [self.get(board) for board in self.registry.ids()]

    def patch(self, twin_id: str, patch: TwinPatch):
        changes = patch.model_dump(exclude_none=True)
        with self.lock:
            current = self.get(twin_id)
            try:
                config = TwinConfig.model_validate({**current["config"], **changes})
            except ValidationError as exc:
                raise HTTPException(422, "Invalid connection configuration") from exc
            self.check_config(config)
            if current["pending_publications"] and changes.keys() - {"enabled", "poll_seconds"}:
                raise HTTPException(409, "Drain pending writes before changing the connection")
            self.registry.update(config)
            return self.get(twin_id)

    def reset(self, twin_id, delete=False):
        with self.lock:
            self.get(twin_id)
            self.registry.reset(twin_id, delete)
            return {"deleted": twin_id} if delete else self.get(twin_id)

    def start(self):
        if self.client.profiles:
            self.thread = threading.Thread(target=self._loop, name="s4t-poller", daemon=True)
            self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=30)

    def _loop(self):
        while not self.stop_event.is_set():
            try:
                self.tick()
            except Exception:
                logger.exception("Could not run the polling cycle")
            self.stop_event.wait(0.2)

    def flush(self, config: TwinConfig):
        for key, payload in self.registry.pending(config.twin_id):
            self.registry.attempt(key)
            body = publication(json.loads(payload)["properties"])
            try:
                correlation = self.client.publish(config, body)
            except RefusedPrediction as exc:
                self.registry.reject(key, exc.status)
                raise
            self.registry.acknowledge(key, correlation)

    def _poll(self, config: TwinConfig, generation: str):
        # The twin keeps one prediction. Deliver older writes before publishing a newer one.
        self.flush(config)
        source = self.client.status(config)
        snapshot = read_snapshot(config, source, self.store.predictor.names)
        enqueue = partial(self.registry.enqueue, twin_id=config.twin_id, generation=generation)
        result = self.store.ingest(
            snapshot.device_id, snapshot.timestamp, snapshot.features, publication=enqueue
        )
        self.flush(config)
        if result["ingestion"] == "duplicate":
            # An old retry must not change a ready board back to warming_up.
            return self.store.latest(snapshot.device_id)["status"]
        return result["status"]

    def _process_board(self, board, raw_config, generation, failures):
        delay = 5
        try:
            data = json.loads(raw_config)
            if not data.get("enabled", True):
                return
            config = TwinConfig.model_validate(data)
            if board != config.twin_id:
                raise ValueError("Board ID does not match stored registration")
            self.check_config(config)
            delay = config.poll_seconds
            status = self._poll(config, generation)
        except Exception as exc:
            # Isolate a failing board and keep raw payloads and credentials out of status responses.
            code = failure_code(exc)
            if code == 500:
                logger.error("Unexpected polling error on %s (%s)", board, type(exc).__name__)
            status = "permission_denied" if code == 403 else "error"
            error = f"HTTP {code} / {type(exc).__name__}"
            failures += 1
            delay = min(max(60, delay), delay * 2 ** min(failures, 10))
            self.registry.schedule(board, status, error, delay, failures)
        else:
            self.registry.schedule(board, status, None, delay, 0)

    def tick(self, force=False):
        with self.lock:
            for row in self.registry.due(force):
                if self.stop_event.is_set():
                    break
                self._process_board(*row)


def admin(x_api_key: Optional[str] = Header(default=None)):
    key = os.getenv("ADMIN_API_KEY")
    if key and (not x_api_key or not secrets.compare_digest(key, x_api_key)):
        raise HTTPException(401, "Management API key required")


def install_routes(app):
    router = APIRouter(prefix="/twins", tags=["S4T integration"], dependencies=[Depends(admin)])

    @router.post("", status_code=201)
    def register(config: TwinConfig):
        """Register a board using a configured authentication profile."""
        return app.state.integration.register(config)

    @router.get("")
    def list_twins():
        return app.state.integration.list()

    @router.get("/{twin_id}")
    def get_twin(twin_id: str):
        return app.state.integration.get(twin_id)

    @router.patch("/{twin_id}")
    def patch(twin_id: str, change: TwinPatch):
        """Pause or resume polling, or update the connection."""
        return app.state.integration.patch(twin_id, change)

    @router.delete("/{twin_id}")
    def delete(twin_id: str):
        """Remove local history, pending writes and registration. The remote twin is unchanged."""
        return app.state.integration.reset(twin_id, delete=True)

    @router.post("/{twin_id}/recalibrate")
    def recalibrate(twin_id: str):
        """Clear local readings and pending writes, then begin a new calibration."""
        return app.state.integration.reset(twin_id)

    app.include_router(router)
