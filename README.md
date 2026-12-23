# Bearing life-stage API

A Dockerized FastAPI service estimates whether a bearing is in the last 20% of its observed lifetime. It runs locally with a saved scikit-learn Random Forest. The optional Stack4Things (S4T) connection reads vibration features and posts the result to the same twin.

**Scope** — Model `binary-rf-c1-v1` was trained on XJTU-SY Condition 1 (35 Hz, 12 kN), bearings 1_1 through 1_4. Bearing 1_5 was held out. The training label comes from elapsed lifetime. A warning does not establish physical damage, a failure probability or a replacement deadline.

[Integration diagram and mock test report](docs/Bearing_S4T_Integration_Report.pdf) · [Input and output JSON guide](docs/Bearing_S4T_JSON_Examples.pdf) · [Example payloads](examples/)

## Run locally

Install Docker with Compose v2. From the directory containing `compose.yaml`, run

```sh
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:8000/health
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to try the API or download the [OpenAPI schema](http://127.0.0.1:8000/openapi.json). If port 8000 is busy, run `export SENSOR_PORT=8080` before starting and use port 8080 in the browser and host commands.

The default service binds to localhost and needs no S4T credentials. Keep this configuration local. Run `docker compose down` to stop it. The `sensor-state` volume preserves SQLite history across restarts. Use one worker per database.

## Try a prediction

Paste this block into a Bash or zsh terminal from the same directory. It uses Python inside the container, creates a new device ID and sends 20 synthetic snapshots. The values stay constant so you can check the API and history logic without a sensor.

```sh
docker compose exec -T bearing-sensor python - <<'PY'
import json
from datetime import datetime, timedelta, timezone
from urllib.request import Request, urlopen
from uuid import uuid4

axis = dict(mean=0, std=0.6, rms=0.6, abs_mean=0.48, peak=2.4,
            peak_to_peak=4.8, skewness=0, kurtosis_pearson=3,
            crest_factor=4, impulse_factor=5, spectral_centroid_hz=6400)
axis.update({f"bandpower_fraction_{i}": 0.2 for i in range(1, 6)})
features = {f"{a}_{k}": v for a in ("h", "v") for k, v in axis.items()}
features["hv_correlation"] = 0.1

device = f"example-{uuid4().hex[:8]}"
start = datetime.now(timezone.utc) - timedelta(minutes=19)
for i in range(20):
    timestamp = (start + timedelta(minutes=i)).isoformat()
    data = dict(device_id=device, timestamp=timestamp, features=features)
    request = Request("http://127.0.0.1:8000/snapshots", json.dumps(data).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        result = json.load(response)
    if i in (0, 18, 19):
        print(i + 1, result["status"], result["prediction"])
print(json.dumps(result, indent=2))
PY
```

Readings 1–19 return `warming_up` with a null prediction. For this example, reading 20 returns `ready`, `earlier_life` and a score around 0.062. The example checks the software flow. It does not measure model accuracy.

## Input and output

| Local request | Purpose |
| --- | --- |
| `GET /health` | Check service status and model version. |
| `GET /model-info` | Inspect the 33 feature names, sampling profile and class definitions. |
| `POST /snapshots` | Submit one observation with `device_id`, a timezone-aware ISO 8601 `timestamp` and a `features` object containing exactly 33 numbers. |
| `GET /devices/{device_id}/prediction` | Read the latest result and its age. Use the ID printed by the example. |

Each device has its own history. Send measurements 60 seconds apart (±1 second). The first 10 readings set the calibration medians and count toward the 20-reading window. A gap restarts the window and retains a completed calibration. Repeating an identical snapshot does not advance the count.

At each full window, the service computes 264 model inputs from absolute and relative features. A `late_life_probability` of 0.5 or above gives `late_life_warning`. Lower scores give `earlier_life`. The `s4t:` ID prefix is reserved for registered twins.

<details>
<summary>Feature definitions for the vibration generator</summary>

Use simultaneous horizontal and vertical acceleration snapshots in g, each with 32,768 samples at 25,600 Hz. Send 16 precomputed fields per axis prefixed with `h_` or `v_`, plus `hv_correlation` (Pearson correlation of the two waveforms). Skip constant channels with undefined correlation.

For each axis, let x be the waveform, c = x − mean(x), and z = c / std(x). Use population standard deviation.

| Suffix | Calculation |
| --- | --- |
| `mean`, `std`, `rms`, `abs_mean` | mean(x), sqrt(mean(c²)), sqrt(mean(x²)), mean(abs(x)) |
| `peak`, `peak_to_peak` | max(abs(x)), max(x) − min(x) |
| `skewness`, `kurtosis_pearson` | mean(z³), mean(z⁴) |
| `crest_factor`, `impulse_factor` | peak / rms, peak / abs_mean |
| `spectral_centroid_hz` | Power-weighted mean frequency in Hz |
| `bandpower_fraction_1` through `bandpower_fraction_5` | Power in each band divided by total power |

Compute power as `abs(numpy.fft.rfft(c))**2` with the DC bin set to zero. Use five equal bands from 0 to 12,800 Hz, each 2,560 Hz wide. Include the lower edge of each band and the final upper edge. Use a positive calibration median for all magnitude and shape features that use log ratios in [inference.py](app/inference.py).

</details>

## Optional S4T connection

The adapter was tested with mock S4T. Live verification is pending. The service makes only these outbound calls.

| Destination | Request | Purpose |
| --- | --- | --- |
| Keystone | `POST /v3/auth/tokens` | Obtain a project-scoped token for the ML service account. |
| Twin API | `GET /twin/{uuid}/status` | Read the latest `reported.timestamp` and `reported.features`. |
| Twin API | `POST /twin/{uuid}/prediction` | Publish a flat `properties` object with status and, when ready, class and score. |

### Sample messages for the simulator

The [replay file](examples/status_replay_01_to_41.jsonl) contains 41 synthetic status responses derived from Bearing1_5. For a fresh test board, expose one JSON object at a time through the status route. Keep its timestamp unchanged until the service has read it. These objects use the S4T `reported` wrapper. The standalone `POST /snapshots` endpoint takes the inner fields plus a `device_id`.

| Reading | Expected payload sent to S4T |
| --- | --- |
| 1 | [Warm-up status](examples/warmup_01.json) |
| 20 | [First prediction](examples/prediction_20.json) |
| 41 | [Late-life warning](examples/prediction_41.json) for the [last reading](examples/status_41.json) with the preceding history |

### Configure a test board

1. Ask the S4T team for the reachable Keystone and Twin API addresses, project, board UUID and a service account with the `twin_predictor` role. The addresses must be reachable **from the container**. Arrange for the generator to provide all 33 features from the same measurement with a new timestamp each minute.
2. Supply `ADMIN_API_KEY` and `S4T_AUTH_PROFILES` through your deployment environment. The first is a private key you choose for local twin management. The second is a JSON string with the structure below. Replace every placeholder and use the site's domain names if they differ from `Default`. Keep credentials out of Git and logs.

```json
{
  "site": {
    "identity_url": "https://identity.example.org/v3/auth/tokens",
    "base_url": "https://twin.example.org",
    "username": "<ml-service-account>",
    "password": "<runtime-secret>",
    "project_name": "<project>",
    "user_domain_name": "Default",
    "project_domain_name": "Default"
  }
}
```

3. With both variables exported, start a separate Compose project on a free port. This keeps S4T registrations and pending writes separate from the local example.

```sh
export SENSOR_PORT=8090
docker compose -p bearing-s4t -f compose.yaml -f compose.s4t.yaml up -d --build --wait
```

4. In [Swagger UI on port 8090](http://127.0.0.1:8090/docs), call **POST /twins** with your `X-API-Key` header and the body below. Replace the sample UUID and match `base_url` exactly to the profile. Registration starts paused.

```json
{
  "twin_id": "00000000-0000-4000-8000-000000000001",
  "base_url": "https://twin.example.org",
  "auth_ref": "site",
  "poll_seconds": 5,
  "enabled": false
}
```

5. When ready to read and publish, call `PATCH /twins/{twin_id}` with `{"enabled":true}`. Monitor `GET /twins/{twin_id}` and pause with `{"enabled":false}`. Each new measurement passes through the same prediction logic as a local snapshot. Repeated polls of the same reading do not fill the window.

During warm-up the adapter sends status, history counts, model version, threshold and source timestamp. Ready results also include `prediction` and `late_life_probability`. The adapter checks the returned properties, `written_at` and `correlation_id`. Pending writes survive a restart.

**Local resets** — `POST /twins/{twin_id}/recalibrate` clears the board's history and pending writes. `DELETE /twins/{twin_id}` also removes the local registration. Both leave the remote twin intact.

To stop the S4T project with the same environment, run `docker compose -p bearing-s4t -f compose.yaml -f compose.s4t.yaml down`.
