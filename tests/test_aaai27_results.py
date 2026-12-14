from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation/aaai27/results"
SCRIPTS = ROOT / "evaluation/aaai27/scripts"

# (expected file, list of commands whose concatenated stdout must reproduce it)
CASES = [
    ("results_check_init.txt", [["summarize_init_overhead.py", "final_state_all.csv", "init_overhead.csv"]]),
    ("results_e1e2e3.txt", [["analyze.py", "final_state_all.csv"]]),
    ("results_e4.txt", [["e4_aggregate.py"], ["e4_residual.py", "final_state_all.csv"]]),
    ("results_e5.txt", [["e5_analyze.py", "e5_runs.csv"]]),
    ("results_e6_bootstrap.txt", [["e6_bootstrap.py", "final_state_all.csv"]]),
    ("results_oracle_rho.txt", [["oracle_rho_cube.py", "final_state_all.csv", "init_overhead.csv",
                                 "oracle_density_cube.csv", "e5_sample.ids"]]),
    # camera-ready learned-rho rows (real-space cube runs) and the end-to-end column
    ("results_learned_rho.txt", [["learned_rho_cube.py", "final_state_all.csv", "init_overhead.csv", "c3_inference_time.csv",
                                  "oracle_density_cube.csv", "learned_rho_c3_direct_cube.csv", "learned_rho_edengnn_cube.csv",
                                  "learned_rho_c3_residual_cube.csv", "native/rho_native_cube1992.csv",
                                  "final_state_camera_ready.csv"]]),
    ("results_e2e_camera_ready.txt", [["e2e_camera_ready.py", "final_state_camera_ready.csv", "init_overhead.csv",
                                       "inference_time_camera_ready.csv"]]),
    ("results_e4_camera_ready.txt", [["e4_residual.py", "final_state_camera_ready.csv"]]),
    ("results_e6_bootstrap_camera_ready.txt", [["e6_bootstrap.py", "final_state_camera_ready.csv"]]),
]

# derived inputs: (file, script and arguments with OUT where the regenerated copy is written)
DERIVED = [
    ("final_state_camera_ready.csv", ["learned_rho_cube.py", "final_state_all.csv", "init_overhead.csv", "c3_inference_time.csv",
                                      "oracle_density_cube.csv", "learned_rho_c3_direct_cube.csv", "learned_rho_edengnn_cube.csv",
                                      "learned_rho_c3_residual_cube.csv", "native/rho_native_cube1992.csv", "OUT"]),
    ("inference_time_camera_ready.csv", ["collect_inference_time.py", "c3_inference_time.csv",
                                         "inference_records/edengnn_dcd_test_set_time.csv",
                                         "inference_records/charge3net_dcd_test_set_time.csv",
                                         "inference_records/charge3net_tcd_pilot80_same_allocation_test_set_time.csv",
                                         "inference_records/charge3net_dcd_retime140.csv",
                                         "inference_records/matrix_inference_time.csv", "OUT"]),
]


class AAAI27ResultsTest(unittest.TestCase):
    def test_summaries_reproduce_byte_for_byte(self) -> None:
        for expected, commands in CASES:
            with self.subTest(expected=expected):
                out = b"".join(
                    subprocess.run(
                        [sys.executable, str(SCRIPTS / cmd[0]), *cmd[1:]],
                        cwd=RESULTS, check=True, capture_output=True,
                    ).stdout
                    for cmd in commands
                )
                self.assertEqual(out, (RESULTS / expected).read_bytes())

    def test_derived_inputs_reproduce_byte_for_byte(self) -> None:
        for expected, cmd in DERIVED:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / expected
                subprocess.run([sys.executable, str(SCRIPTS / cmd[0]), *[str(out) if a == "OUT" else a for a in cmd[1:]]],
                               cwd=RESULTS, check=True, capture_output=True)
                self.assertEqual(out.read_bytes(), (RESULTS / expected).read_bytes())


if __name__ == "__main__":
    unittest.main()
