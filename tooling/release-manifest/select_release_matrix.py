#!/usr/bin/env python3
"""Filter the release-binaries matrix before any build job is instantiated."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from windows_shared_plugin import shared_row


MATRIX_PATH = Path(__file__).resolve().parent / "release_binaries_matrix.json"


def load_matrix(path: Path = MATRIX_PATH) -> list[dict[str, Any]]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        raise SystemExit(f"{path} must contain a JSON array")
    return rows


def known_targets(rows: list[dict[str, Any]]) -> list[str]:
    targets: list[str] = []
    for row in rows:
        target = row.get("target")
        if isinstance(target, str):
            targets.append(target)
    return targets


def is_windows_release_row(row: dict[str, Any]) -> bool:
    """Whether a matrix row builds a Windows leg.

    Single predicate for every skip-windows consumer (matrix selection,
    completeness accounting, finalization) so the row set cannot drift
    between them. Matches the `pc-windows-msvc` Rust-target infix shared by
    the neutral host, the GPU plugin legs, and the ARM64 leg.
    """
    target = row.get("target")
    return isinstance(target, str) and "pc-windows-msvc" in target


def without_windows_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the matrix without Windows legs.

    Fail-closed: refusing to produce an empty matrix rather than letting a
    caller release nothing and call it success.
    """
    kept = [row for row in rows if not is_windows_release_row(row)]
    if not kept:
        raise SystemExit("skip-windows filtered every matrix row; refusing an empty release matrix")
    return kept


def is_apple_release_row(row: dict[str, Any]) -> bool:
    """Whether a matrix row builds an Apple (macOS) CLI leg.

    Single predicate for every skip-apple consumer so the row set cannot
    drift between selection and completeness accounting. Matches the
    `apple-darwin` Rust-target infix shared by the Intel and arm64 rows; the
    separately-jobbed xcframework SDK artifact follows the same flag in the
    workflow rather than appearing in this matrix.
    """
    target = row.get("target")
    return isinstance(target, str) and "apple-darwin" in target


def without_apple_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the matrix without Apple legs.

    Fail-closed: refusing to produce an empty matrix rather than letting a
    caller release nothing and call it success.
    """
    kept = [row for row in rows if not is_apple_release_row(row)]
    if not kept:
        raise SystemExit("skip-apple filtered every matrix row; refusing an empty release matrix")
    return kept


def select_matrix(
    rows: list[dict[str, Any]],
    only_target: str,
    skip_windows: bool = False,
    skip_apple: bool = False,
) -> list[dict[str, Any]]:
    if skip_windows:
        rows = without_windows_rows(rows)
    if skip_apple:
        rows = without_apple_rows(rows)
    # The input also defines the per-target qualification cells. Keep it
    # intact for diagnostics and signing. Coalesce only the physical builds.
    if only_target:
        exact = [row for row in rows if row.get("target") == only_target]
        if exact:
            return exact
    builds = []
    grouped = set()
    for row in rows:
        provider = row.get("provider")
        if (row.get("distribution") == "plugin" and provider in {"cuda", "hip"}
                and not row.get("experimental")):
            if provider not in grouped:
                builds.append(shared_row(provider, rows))
                grouped.add(provider)
        else:
            builds.append(row)
    if not only_target:
        return builds
    selected = [row for row in builds if row.get("target") == only_target]
    if not selected:
        if skip_windows or skip_apple:
            filters = " and ".join(
                name for name, active in (("skip-windows", skip_windows), ("skip-apple", skip_apple)) if active
            )
            raise SystemExit(
                f"unknown only_target {only_target!r} under {filters}; expected one of: "
                + ", ".join(known_targets(rows + builds))
            )
        expected = ", ".join(known_targets(rows + builds))
        raise SystemExit(
            f"unknown only_target {only_target!r}; expected one of: {expected}"
        )
    return selected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-target", default="")
    parser.add_argument(
        "--skip-windows",
        action="store_true",
        help="Drop every pc-windows-msvc leg (temporary: no Azure signing). "
        "Formal releases allow only this filter; diagnostics combine it with --only-target.",
    )
    parser.add_argument(
        "--skip-apple",
        action="store_true",
        help="Drop every apple-darwin leg (temporary: no Apple runner capacity). "
        "Formal releases allow only this filter; diagnostics combine it with --only-target.",
    )
    args = parser.parse_args()
    selected = select_matrix(
        load_matrix(), args.only_target, args.skip_windows, args.skip_apple
    )
    sys.stdout.write(json.dumps(selected, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
