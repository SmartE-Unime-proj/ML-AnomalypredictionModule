import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse

from .inference import Predictor
from .integration import Integration, install_routes
from .schemas import Prediction, Snapshot, validate_snapshot
from .store import StateError, Store

BASE = Path(__file__).resolve().parents[1]


def create_app(
    db_path=None,
    model_dir=None,
    integration_autostart=True,
    integration_transport=None,
    auth_profiles=None,
):

    @asynccontextmanager
    async def lifespan(app):
        predictor = Predictor(model_dir or BASE / "models")
        app.state.predictor = predictor
        app.state.store = Store(
            db_path or os.getenv("STATE_DB", str(BASE / "runtime/state.sqlite3")), predictor
        )
        app.state.integration = Integration(
            app.state.store, transport=integration_transport, profiles=auth_profiles
        )
        if integration_autostart:
            app.state.integration.start()
        try:
            yield
        finally:
            app.state.integration.stop()

    app = FastAPI(
        title="Bearing lifecycle virtual sensor",
        version="1.2.1",
        description=(
            "Estimate the life stage of an XJTU-SY condition 1 bearing from 33 vibration "
            "features per snapshot. This experimental score cannot verify damage or replacement urgency."
        ),
        lifespan=lifespan,
    )

    @app.exception_handler(StateError)
    async def state_error(request, exc):
        return JSONResponse(status_code=exc.code, content={"detail": str(exc)})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        # Raw inputs may contain non-finite numbers that cannot be encoded in JSON.
        details = [{key: error[key] for key in ("loc", "msg", "type")} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": details})

    @app.get("/", include_in_schema=False)
    def home():
        return RedirectResponse(url="/docs", status_code=307)

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": app.state.predictor.meta["model_version"]}

    @app.get("/model-info")
    def model_info():
        return app.state.predictor.meta

    @app.post("/snapshots", response_model=Prediction)
    def ingest(snapshot: Snapshot):
        """Submit one local observation. Prediction starts at the twentieth consecutive reading."""
        if snapshot.device_id.startswith("s4t:"):
            raise HTTPException(409, "The s4t: namespace is reserved for registered boards")
        validate_snapshot(snapshot, app.state.predictor.names)
        try:
            return app.state.store.ingest(snapshot.device_id, snapshot.timestamp, snapshot.features)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/devices/{device_id}/prediction")
    def latest(device_id: str):
        """Return the last accepted reading’s result and age without polling the twin."""
        result = app.state.store.latest(device_id)
        age = (
            datetime.now(timezone.utc) - datetime.fromisoformat(result["timestamp"])
        ).total_seconds()
        result.update(data_age_seconds=age, stale=age > 120, timestamp_in_future=age < -60)
        return result

    install_routes(app)
    return app


app = create_app()
