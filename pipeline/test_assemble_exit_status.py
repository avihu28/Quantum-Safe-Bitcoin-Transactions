"""CLI failure reporting with synthetic, deliberately unsearched candidates.

Run with Python 3.9+. Set QSB_PIPELINE_DIR to exercise another source snapshot.
No network, wallets, valid mining solutions, or crypto test doubles are used.
"""
import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


PIPELINE = Path(os.environ.get("QSB_PIPELINE_DIR", Path(__file__).parent)).resolve()


class AssembleExitStatusTests(unittest.TestCase):
    def run_cli(self, directory, *args):
        return subprocess.run(
            [sys.executable, str(PIPELINE / "qsb_pipeline.py"), *args],
            cwd=directory, capture_output=True, text=True, timeout=30,
        )

    def assert_rejection(self, old_outputs, hash_mode=None):
        with tempfile.TemporaryDirectory(prefix="qsb-exit-test-") as temp:
            directory = Path(temp)
            setup = self.run_cli(directory, "setup", "--config", "test", "--seed", "42")
            self.assertEqual(setup.returncode, 0, setup.stdout + setup.stderr)
            state_path = directory / "qsb_state.json"
            if hash_mode is not None:
                state = json.loads(state_path.read_text())
                state['hash_mode'] = hash_mode
                state_path.write_text(json.dumps(state))
            state_before = state_path.read_bytes()
            for name, value in old_outputs.items():
                (directory / name).write_bytes(value)

            result = self.run_cli(
                directory, "assemble", "--research-invalid-template", "--locktime", "0",
                "--sequence", "4294967294", "--version", "1",
                "--round1", "0,1", "--round2", "0,1",
                "--funding-txid", "01" * 32, "--funding-vout", "0",
                "--funding-value", "50000",
            )
            # Confirm we exercised the intended rejection, rather than a crash
            # from an import failure or malformed command-line arguments.
            expected = ("assemble supports single-hash locks only" if hash_mode is not None
                        else "ERROR: could not recover pinning key_nonce")
            self.assertIn(expected, result.stdout)
            self.assertNotIn("Traceback", result.stderr)
            self.assertNotIn("Spending transaction assembled!", result.stdout)
            self.assertEqual(state_path.read_bytes(), state_before)
            for name in ("qsb_raw_tx.hex", "qsb_solution.json"):
                if name in old_outputs:
                    self.assertEqual((directory / name).read_bytes(), old_outputs[name])
                else:
                    self.assertFalse((directory / name).exists())
            self.assertNotEqual(result.returncode, 0, "Rejected candidate reported success")

    def test_rejected_candidate_reports_failure(self):
        self.assert_rejection({})

    def test_upstream_pr6_unsupported_hash_mode_reports_failure(self):
        self.assert_rejection({}, hash_mode="sha256_double")

    def test_existing_outputs_do_not_make_rejection_successful(self):
        self.assert_rejection({
            "qsb_raw_tx.hex": b"synthetic old transaction placeholder\n",
            "qsb_solution.json": b'{"synthetic_old_solution": true}\n',
        })


if __name__ == "__main__":
    unittest.main()
