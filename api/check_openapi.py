"""OpenAPI / response-model check: ``python -m api.check_openapi [--write docs/openapi.json]``.

1. The OpenAPI schema exports cleanly: it builds, round-trips through JSON, every ``$ref``
   resolves, and every route's 200 response points at a named component schema (no bare
   ``{}`` / untyped ``object`` responses).
2. Every endpoint, called on the demo dataset (including filtered / unlabelled-style
   variants), returns 200 and validates against its model.
3. No field is lost: the raw view dict and the model-serialised response have the same keys
   at every level, so a field added to :mod:`api.views` without a model update fails here.

Exits non-zero with a list of problems on failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from api import views
from api.main import create_app
from engine.schema import SHOP_ID

# route -> (component schema name expected on the 200 response, is a list)
EXPECTED: dict[str, tuple[str, bool]] = {
    "/health": ("Health", False),
    "/datasets": ("DatasetSummary", True),
    "/datasets/{dataset_id}": ("DatasetSummary", False),
    "/overview": ("Overview", False),
    "/shops": ("ShopPage", False),
    "/shops/{shop_id}": ("Dossier", False),
    "/metrics": ("Metrics", False),
    "/queue": ("Queue", False),
    "/map": ("MapData", False),
    "/alerts": ("Alerts", False),
}


def _refs(node: Any) -> list[str]:
    if isinstance(node, dict):
        out = [node["$ref"]] if isinstance(node.get("$ref"), str) else []
        for v in node.values():
            out += _refs(v)
        return out
    if isinstance(node, list):
        return [r for v in node for r in _refs(v)]
    return []


def check_schema(spec: dict) -> list[str]:
    problems: list[str] = []
    spec = json.loads(json.dumps(spec))  # must be plain JSON
    comps = spec.get("components", {}).get("schemas", {})
    for ref in set(_refs(spec)):
        name = ref.rsplit("/", 1)[-1]
        if not ref.startswith("#/components/schemas/") or name not in comps:
            problems.append(f"unresolved $ref {ref}")
    paths = spec.get("paths", {})
    for route, (model, is_list) in EXPECTED.items():
        op = paths.get(route, {}).get("get")
        if op is None:
            problems.append(f"{route}: missing from OpenAPI paths")
            continue
        schema = op.get("responses", {}).get("200", {}).get("content", {}).get("application/json", {}).get("schema", {})
        target = schema.get("items", {}) if is_list else schema
        if is_list and schema.get("type") != "array":
            problems.append(f"{route}: 200 response is not an array")
        if target.get("$ref") != f"#/components/schemas/{model}":
            problems.append(f"{route}: 200 response should be {model}, got {json.dumps(schema)[:120]}")
    for route in paths:
        if route not in EXPECTED and route not in ("/openapi.json",):
            problems.append(f"{route}: route has no expected response model in check_openapi.EXPECTED")
    return problems


def _key_diff(raw: Any, out: Any, path: str = "$") -> list[str]:
    if isinstance(raw, dict) and isinstance(out, dict):
        diffs = [f"{path}.{k}: dropped by model" for k in raw.keys() - out.keys()]
        diffs += [f"{path}.{k}: not in view output" for k in out.keys() - raw.keys() if out[k] is not None]
        for k in raw.keys() & out.keys():
            diffs += _key_diff(raw[k], out[k], f"{path}.{k}")
        return diffs
    if isinstance(raw, list) and isinstance(out, list):
        return [d for i, (a, b) in enumerate(zip(raw[:5], out[:5])) for d in _key_diff(a, b, f"{path}[{i}]")]
    return []


def check_responses(client: TestClient) -> list[str]:
    problems: list[str] = []
    ds = client.app.state.datasets["demo"]
    sid = str(ds.queue.iloc[0][SHOP_ID])
    district = views.districts(ds)[0]

    calls: list[tuple[str, Any]] = [
        ("/health", None),
        ("/datasets", None),
        ("/datasets/demo", None),
        ("/overview", lambda: views.overview(ds)),
        (f"/overview?district={district}", lambda: views.overview(ds, district)),
        ("/shops", lambda: views.shop_list(ds)),
        (f"/shops?band=high&sort=leakage&district={district}", lambda: views.shop_list(ds, band="high", sort="leakage", district=district)),
        (f"/shops/{sid}", lambda: views.dossier(ds, sid)),
        (f"/shops/{sid}?flagged_only=true&limit=5", lambda: views.dossier(ds, sid, flagged_only=True, limit=5)),
        ("/metrics", lambda: views.metrics(ds)),
        ("/queue", lambda: views.queue(ds, limit=client.app.state.settings.queue_top_n)),
        ("/queue?include_zero=true&limit=500", lambda: views.queue(ds, include_zero=True, limit=500)),
        ("/map", lambda: views.map_points(ds)),
        ("/alerts?window_hours=744&limit=500", lambda: views.alerts(ds, window_hours=744, limit=500)),
    ]
    for url, raw_fn in calls:
        r = client.get(url)
        if r.status_code != 200:
            problems.append(f"GET {url}: HTTP {r.status_code} {r.text[:200]}")
            continue
        if raw_fn is not None:
            raw = json.loads(json.dumps(raw_fn(), default=str))
            problems += [f"GET {url}: {d}" for d in _key_diff(raw, r.json())]

    for url in ("/shops/NOPE", "/overview?district=Atlantis", "/metrics?dataset=nope"):
        r = client.get(url)
        if r.status_code != 404 or "detail" not in r.json():
            problems.append(f"GET {url}: expected 404 with detail, got {r.status_code}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", type=Path, help="Also write the OpenAPI JSON to this path")
    args = ap.parse_args(argv)

    app = create_app()
    spec = app.openapi()
    problems = check_schema(spec)
    with TestClient(app) as client:
        problems += check_responses(client)

    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(json.dumps(spec, indent=2) + "\n")
        print(f"wrote {args.write}")
    n_models = len(spec.get("components", {}).get("schemas", {}))
    if problems:
        print(f"OpenAPI check FAILED ({len(problems)} problems):")
        for p in problems:
            print(f"  - {p}")
        return 1
    print(f"OpenAPI check OK: {len(spec['paths'])} paths, {n_models} component schemas, all responses validate with no dropped fields.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
