"""Reject the known invalid spending layout before any state/artifact side effect."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import qsb_pipeline as qp


class TemplateGateTests(unittest.TestCase):
    def test_all_entry_points_refuse_before_reading_state(self):
        for command in (qp.cmd_export, qp.cmd_assemble, qp.cmd_fund):
            with self.subTest(command=command.__name__), contextlib.redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit) as exc:
                    command(SimpleNamespace())
                self.assertEqual(exc.exception.code, 2)
                self.assertIn('bad-txns-vout-empty', err.getvalue())

    def test_research_opt_in_is_explicit_and_warns(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            qp.require_research_template(SimpleNamespace(research_invalid_template=True))
        self.assertIn('RESEARCH ONLY', err.getvalue())
        self.assertIn('even if its scripts pass', err.getvalue())

    def test_cli_refusal_preserves_existing_artifacts(self):
        funding = ['--funding-txid', '01' * 32, '--funding-vout', '0', '--funding-value', '50000']
        commands = [
            ['export', *funding],
            ['assemble', *funding, '--locktime', '0', '--sequence', '4294967294',
             '--round1', '0,1', '--round2', '0,1'],
            ['fund', '--input-txid', '01' * 32, '--input-vout', '0', '--input-value', '60000',
             '--qsb-value', '50000', '--change-address', '02' * 20],
        ]
        script = str(Path(qp.__file__).resolve())
        for args in commands:
            with self.subTest(command=args[0]), tempfile.TemporaryDirectory() as td:
                directory = Path(td)
                originals = {name: b'caller-owned sentinel\n' for name in (
                    'qsb_state.json', 'qsb_raw_tx.hex', 'qsb_solution.json', 'pinning.bin')}
                for name, value in originals.items():
                    (directory / name).write_bytes(value)
                result = subprocess.run([sys.executable, script, *args], cwd=td,
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertIn('bad-txns-vout-empty', result.stderr)
                self.assertNotIn('Traceback', result.stderr)
                self.assertNotIn('Submit via Slipstream', result.stdout)
                self.assertEqual({p.name: p.read_bytes() for p in directory.iterdir()}, originals)


if __name__ == '__main__':
    unittest.main()
