from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_MEMBERS = {
    "output_HR0.npz",
    "output_SR.npz",
    "output_DM0.npz",
    "OUT.Scf-Spinoff-H/Scf-Spinoff-H-CHARGE-DENSITY.restart",
    "OUT.Scf-Spinoff-H/STRU.cif",
    "OUT.Scf-Spinoff-H/chg.cube.header",
    "OUT.Scf-Spinoff-H/charge_grid.json",
    "provenance.json",
}


class ReleaseTest(unittest.TestCase):
    def test_example_checksums_and_members(self) -> None:
        checksum_file = ROOT / "data/manifests/SHA256SUMS"
        records = []
        for line in checksum_file.read_text().splitlines():
            digest, relative = line.split(maxsplit=1)
            records.append((digest, relative))
        self.assertEqual(len(records), 3)

        for expected, relative in records:
            archive = ROOT / relative
            actual = hashlib.sha256(archive.read_bytes()).hexdigest()
            self.assertEqual(actual, expected)
            material_id = archive.name.removesuffix(".tar.gz")
            with tarfile.open(archive, "r:gz") as handle:
                members = {
                    name.removeprefix(f"{material_id}/")
                    for name in handle.getnames()
                }
                self.assertTrue(REQUIRED_MEMBERS.issubset(members))

    def test_split_contract(self) -> None:
        split = json.loads((ROOT / "data/splits/rhohd43k_split.json").read_text())
        self.assertEqual(len(split["train"]), 39851)
        self.assertEqual(len(split["validation"]), 2000)
        self.assertEqual(len(split["test"]), 2000)
        ids = split["train"] + split["validation"] + split["test"]
        self.assertEqual(len(ids), 43851)
        self.assertEqual(len(set(ids)), 43851)

    def test_closed_loop_subset(self) -> None:
        ids = [
            line.strip()
            for line in (ROOT / "inference/manifests/test1999.ids").read_text().splitlines()
            if line.strip()
        ]
        self.assertEqual(len(ids), 1999)
        self.assertEqual(len(set(ids)), 1999)
        with (ROOT / "inference/manifests/test1999_manifest.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1999)
        self.assertEqual({row["material_id"] for row in rows}, set(ids))

    def test_scf_analyzer_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            benchmark = root / "benchmark"
            reference = root / "reference"
            leaf = benchmark / "hamgnn_h_direct" / "hamgnn_h_direct__agm000000001"
            model_log = leaf / "OUT.SCFInit_hamgnn_h_direct" / "running_scf.log"
            reference_log = reference / "agm000000001" / "OUT.Scf-Spinoff-H" / "running_scf.log"
            model_log.parent.mkdir(parents=True)
            reference_log.parent.mkdir(parents=True)
            model_log.write_text("#ELEC ITER# 12\n#SCF IS CONVERGED#\n")
            reference_log.write_text("#ELEC ITER# 16\n#SCF IS CONVERGED#\n")
            leaf.joinpath("running.log").write_text("GE1 0 0 0 12.0\n")
            reference.joinpath("agm000000001", "running.log").write_text(
                "GE1 0 0 0 16.0\n"
            )
            output = root / "output"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "evaluation/scripts/analyze_scf_table4.py"),
                    str(benchmark),
                    "--reference-root",
                    str(reference),
                    "--output-dir",
                    str(output),
                    "--cases",
                    "hamgnn_h_direct",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            with (output / "table4_summary.csv").open(newline="") as handle:
                summary = next(csv.DictReader(handle))
            self.assertEqual(float(summary["median_delta_iterations"]), 4.0)
            self.assertEqual(float(summary["median_time_speedup"]), 16.0 / 12.0)

    def test_released_scf_results(self) -> None:
        results = ROOT / "evaluation/results"
        with (results / "table4_details.csv").open(newline="") as handle:
            details = list(csv.DictReader(handle))
        with (results / "table4_summary.csv").open(newline="") as handle:
            summary = {row["case"]: row for row in csv.DictReader(handle)}
        self.assertEqual(len(details), 23988)
        self.assertEqual(len(summary), 12)
        self.assertEqual(int(summary["charge3net_tcd"]["faster"]), 1806)
        self.assertEqual(int(summary["hamgnn_h_direct"]["faster"]), 0)
        self.assertEqual(int(summary["deephe3_h_direct"]["faster"]), 1)
        self.assertEqual(int(summary["nextham_h_delta"]["paired_n"]), 1990)


if __name__ == "__main__":
    unittest.main()
