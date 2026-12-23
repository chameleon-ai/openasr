from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

from select_release_matrix import (
    MATRIX_PATH,
    is_apple_release_row,
    is_windows_release_row,
    load_matrix,
    select_matrix,
    without_apple_rows,
    without_windows_rows,
)


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "release-binaries.yml"
SCRIPT = Path(__file__).resolve().parent / "select_release_matrix.py"


class SelectReleaseMatrixTests(unittest.TestCase):
    def test_full_release_groups_only_reviewed_plugins(self) -> None:
        rows = load_matrix()
        selected = select_matrix(rows, "")
        unchanged = [r for r in rows if r.get("provider") not in {"cuda", "hip"}]
        self.assertEqual([r for r in selected if not r.get("shared_plugin")], unchanged)
        self.assertEqual(len(selected), len(rows) - 18)
        for provider, prefix in [("cuda", "cuda"), ("hip", "rocm")]:
            row, = [r for r in selected if r.get("provider") == provider]
            self.assertTrue(row["shared_plugin"])
            self.assertTrue(row["vendor_owner"])
            self.assertEqual(row["asset"], f"windows-x86_64-{prefix}-shared-plugin")
            self.assertEqual(select_matrix(rows, row["target"]), [row])
            self.assertNotIn(f"{provider}_gpu_target", row)
            if provider == "cuda":
                self.assertEqual(row["cuda_toolkit"], "12.8.1")
            for cell in rows:
                if cell.get("provider") == provider:
                    self.assertEqual(select_matrix(rows, cell["target"]), [cell])

    def test_missing_or_divergent_cell_cannot_create_a_shared_build(self) -> None:
        rows = load_matrix()
        first = next(r for r in rows if r.get("provider") == "hip")
        with self.assertRaises(ValueError):
            select_matrix([r for r in rows if r != first], "")
        first["features"] = "other"
        with self.assertRaises(ValueError):
            select_matrix(rows, "")

    def test_exact_target_returns_one_row(self) -> None:
        selected = select_matrix(load_matrix(), "x86_64-apple-darwin")
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["target"], "x86_64-apple-darwin")
        self.assertEqual(selected[0]["os"], "macos-15-intel")

    def test_skip_windows_drops_every_pc_windows_msvc_row(self) -> None:
        rows = load_matrix()
        windows = [row for row in rows if is_windows_release_row(row)]
        self.assertGreater(len(windows), 0)
        kept = without_windows_rows(rows)
        self.assertEqual(len(kept), len(rows) - len(windows))
        for row in kept:
            self.assertNotIn("pc-windows-msvc", row.get("target", ""))
        self.assertTrue(all("pc-windows-msvc" in row.get("target", "") for row in windows))

    def test_skip_windows_with_only_target_keeps_single_non_windows_row(self) -> None:
        selected = select_matrix(load_matrix(), "x86_64-apple-darwin", True)
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["target"], "x86_64-apple-darwin")

    def test_skip_windows_with_windows_only_target_fails_closed(self) -> None:
        with self.assertRaises(SystemExit):
            select_matrix(load_matrix(), "x86_64-pc-windows-msvc-neutral", True)

    def test_cli_skip_windows_prints_compact_json_without_windows_rows(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "--skip-windows"],
            check=True,
            capture_output=True,
            text=True,
        )
        parsed = json.loads(completed.stdout)
        self.assertEqual(completed.stdout, json.dumps(parsed, separators=(",", ":")))
        self.assertGreater(len(parsed), 0)
        for row in parsed:
            self.assertNotIn("pc-windows-msvc", row.get("target", ""))

    def test_skip_apple_drops_every_apple_darwin_row(self) -> None:
        rows = load_matrix()
        apple = [row for row in rows if is_apple_release_row(row)]
        self.assertGreater(len(apple), 0)
        kept = without_apple_rows(rows)
        self.assertEqual(len(kept), len(rows) - len(apple))
        for row in kept:
            self.assertNotIn("apple-darwin", row.get("target", ""))
        for row in apple:
            self.assertIn("apple-darwin", row.get("target", ""))

    def test_skip_apple_with_only_target_keeps_single_non_apple_row(self) -> None:
        selected = select_matrix(
            load_matrix(), "x86_64-pc-windows-msvc-neutral", skip_apple=True
        )
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["target"], "x86_64-pc-windows-msvc-neutral")

    def test_skip_apple_with_apple_only_target_fails_closed(self) -> None:
        with self.assertRaises(SystemExit):
            select_matrix(load_matrix(), "x86_64-apple-darwin", skip_apple=True)

    def test_both_skips_keep_only_non_windows_non_apple_rows(self) -> None:
        kept = without_apple_rows(without_windows_rows(load_matrix()))
        self.assertGreater(len(kept), 0)
        for row in kept:
            self.assertNotIn("pc-windows-msvc", row.get("target", ""))
            self.assertNotIn("apple-darwin", row.get("target", ""))

    def test_cli_skip_apple_prints_compact_json_without_apple_rows(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "--skip-apple"],
            check=True,
            capture_output=True,
            text=True,
        )
        parsed = json.loads(completed.stdout)
        self.assertEqual(completed.stdout, json.dumps(parsed, separators=(",", ":")))
        self.assertGreater(len(parsed), 0)
        for row in parsed:
            self.assertNotIn("apple-darwin", row.get("target", ""))

    def test_windows_arm64_uses_v143_runner(self) -> None:
        row, = select_matrix(load_matrix(), "aarch64-pc-windows-msvc")
        self.assertEqual(row["os"], "windows-2022")

    def test_unknown_target_fails_closed(self) -> None:
        with self.assertRaises(SystemExit) as raised:
            select_matrix(load_matrix(), "not-a-real-target")
        message = str(raised.exception)
        self.assertIn("not-a-real-target", message)
        self.assertIn("x86_64-apple-darwin", message)

    def test_cli_prints_only_compact_json(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "--only-target", ""],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.stderr, "")
        parsed = json.loads(completed.stdout)
        self.assertIsInstance(parsed, list)
        self.assertEqual(completed.stdout, json.dumps(parsed, separators=(",", ":")))
        self.assertNotIn("\n", completed.stdout)
        self.assertEqual(parsed, select_matrix(load_matrix(), ""))

    def test_cli_unknown_target_exits_one_without_json(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(SCRIPT), "--only-target", "not-a-real-target"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 1)
        self.assertEqual(completed.stdout, "")
        self.assertIn("not-a-real-target", completed.stderr)
        self.assertIn("x86_64-apple-darwin", completed.stderr)

    def test_workflow_wires_selected_json_into_build_include(self) -> None:
        workflow = WORKFLOW.read_text(encoding="utf-8")
        self.assertTrue(MATRIX_PATH.is_file())
        self.assertIsInstance(json.loads(MATRIX_PATH.read_text(encoding="utf-8")), list)
        self.assertIn("select_release_matrix.py", workflow)
        self.assertIn("fromJSON(needs.select-matrix.outputs.include)", workflow)
        self.assertIn("\n  select-matrix:\n", workflow)

    def test_linux_release_legs_pin_digest_containers(self) -> None:
        rows = {row["target"]: row for row in load_matrix()}
        for suffix, lock in [
            ("", "linux-build-env.lock"),
            ("-cuda", "linux-cuda.lock"),
            ("-rocm", "linux-rocm.lock"),
        ]:
            with self.subTest(image=lock):
                pinned = (ROOT / ".github/ci" / lock).read_text(encoding="utf-8").strip()
                self.assertRegex(
                    pinned,
                    rf"^ghcr\.io/chameleon-ai/openasr-ci-linux{suffix}@sha256:[0-9a-f]{{64}}$",
                )
                self.assertEqual(rows[f"x86_64-unknown-linux-gnu{suffix}"]["container"], pinned)
        self.assertNotIn("container", rows["x86_64-unknown-linux-gnu-vulkan"])
        self.assertNotIn("container", rows["aarch64-unknown-linux-gnu"])
        self.assertNotIn("container", rows["x86_64-pc-windows-msvc-neutral"])


if __name__ == "__main__":
    unittest.main()
