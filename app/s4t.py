"""Outbound Stack4Things contract. Only Keystone, status and prediction are used."""

import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

AUTH = "/v3/auth/tokens"
STATUS = "/twin/{twin_id}/status"
PREDICTION = "/twin/{twin_id}/prediction"


def origin(value):
    parsed = urlparse(value)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in ("", "/")
        or parsed.params
        or parsed.query
        or parsed.fragment
        or any(ch.isspace() for ch in value)
    ):
        raise ValueError("Expected an HTTP(S) origin without credentials or path")
    if parsed.port == 0:
        raise ValueError("Expected a nonzero port")
    return value.rstrip("/")


class Profile(BaseModel):
    """Both destinations are pinned by runtime configuration, never by a remote response."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    identity_url: str
    base_url: str
    username: str = Field(min_length=1)
    password: SecretStr = Field(min_length=1)
    project_name: str = Field(min_length=1)
    user_domain_name: str = "Default"
    project_domain_name: str = "Default"

    @field_validator("identity_url")
    @classmethod
    def keystone(cls, value):
        if not value.endswith(AUTH):
            raise ValueError("Expected the Keystone v3 token URL")
        return origin(value[: -len(AUTH)]) + AUTH

    @field_validator("base_url")
    @classmethod
    def twin_api(cls, value):
        return origin(value)


class RemoteError(Exception):
    def __init__(self, status):
        self.status = status
        super().__init__("Remote HTTP " + str(status))


class RefusedPrediction(RemoteError):
    """The prediction endpoint explicitly refused this payload."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def http_json(method, url, headers, body=None):
    data = None if body is None else json.dumps(body, allow_nan=False).encode()
    req = Request(
        url, data=data, method=method, headers={**headers, "Content-Type": "application/json"}
    )
    try:
        with build_opener(NoRedirect).open(req, timeout=5) as response:
            raw = response.read(2 * 1024 * 1024)
            return response.status, dict(response.headers), json.loads(raw) if raw else {}
    except HTTPError as exc:
        raise RemoteError(exc.code) from None
    except (URLError, TimeoutError, ConnectionError):
        raise RemoteError(503) from None
    except ValueError:
        raise RemoteError(502) from None


def publication(result):
    """Allow only the agreed flat fields. Also normalizes queued v1.1 messages."""
    fields = ("status", "history_count", "history_required", "model_version", "decision_threshold")
    if result["status"] == "ready":
        fields += ("prediction", "late_life_probability")
    properties = {name: result[name] for name in fields}
    properties["source_timestamp"] = result.get("source_timestamp") or result["timestamp"]
    if any(
        type(v) not in (str, bool, int, float) or (isinstance(v, str) and len(v) > 256)
        for v in properties.values()
    ):
        raise ValueError("Invalid prediction property")
    return {"properties": properties}


class Client:
    def __init__(self, profiles, transport=None):
        self.profiles = {
            name: Profile.model_validate(profile) for name, profile in profiles.items()
        }
        self.transport = transport or http_json
        self.tokens = {}

    def token(self, ref):
        if ref not in self.tokens:
            profile = self.profiles[ref]
            user = {
                "name": profile.username,
                "domain": {"name": profile.user_domain_name},
                "password": profile.password.get_secret_value(),
            }
            project = {
                "name": profile.project_name,
                "domain": {"name": profile.project_domain_name},
            }
            body = {
                "auth": {
                    "identity": {"methods": ["password"], "password": {"user": user}},
                    "scope": {"project": project},
                }
            }
            code, headers, _ = self.transport("POST", profile.identity_url, {}, body)
            token = next((v for k, v in headers.items() if k.lower() == "x-subject-token"), None)
            if code != 201 or not token:
                raise RemoteError(502)
            self.tokens[ref] = token
        return self.tokens[ref]

    def _call(self, config, body=None):
        ref = config.auth_ref
        base = self.profiles[ref].base_url
        if base != config.base_url:
            raise ValueError("Unapproved Twin API origin")
        method, route = ("GET", STATUS) if body is None else ("POST", PREDICTION)
        url = base + route.format(twin_id=config.twin_id)
        for attempt in range(2):
            headers = {"X-Auth-Token": self.token(ref)}
            try:
                code, _, data = self.transport(method, url, headers, body)
                if code != 200 or not isinstance(data, dict):
                    raise RemoteError(502)
                return data
            except RemoteError as exc:
                if body is not None and exc.status in (400, 422):
                    raise RefusedPrediction(exc.status) from exc
                if exc.status != 401:
                    raise
                self.tokens.pop(ref, None)
                if attempt:
                    raise

    def status(self, config):
        return self._call(config)

    def publish(self, config, body):
        ack = self._call(config, body)
        stored = ack.get("properties")
        if (
            ack.get("ok") is not True
            or not isinstance(ack.get("correlation_id"), str)
            or not ack["correlation_id"]
            or not isinstance(stored, dict)
            or not isinstance(stored.get("written_at"), str)
            or not stored["written_at"]
            or any(stored.get(k) != v for k, v in body["properties"].items())
        ):
            raise RemoteError(502)
        return ack["correlation_id"]
