from __future__ import annotations

import subprocess
import sys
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


if __name__ == "__main__":
    unittest.main()
