"""Metadata check: exact against the guide, pass or fail per item, never scored. Elevation allowed 0.25 deg."""

from __future__ import annotations

ELEVATION_TOL_DEG = 0.25


def check(got: dict, truth: dict) -> dict:
    items = {}
    for k, want in truth.items():
        g = got.get(k)
        if k.endswith("_elevation_deg"):
            ok = (
                isinstance(g, (int, float))
                and not isinstance(g, bool)
                and abs(g - want) <= ELEVATION_TOL_DEG
            )
        elif isinstance(want, list):
            ok = isinstance(g, list) and sorted(map(str, g)) == sorted(want)
        else:
            ok = g == want
        items[k] = {"passed": bool(ok), "got": g, "truth": want}
    return {
        "items": items,
        "all_passed": all(v["passed"] for v in items.values()),
        "failed": [k for k, v in items.items() if not v["passed"]],
    }
