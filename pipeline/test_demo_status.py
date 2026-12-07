"""Demo reporting and orchestration checks; no full puzzle solution is claimed."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import qsb_pipeline as pipeline


class DemoStatusTests(unittest.TestCase):
    def test_real_demo_reports_skipped_verification(self):
        with tempfile.TemporaryDirectory() as td:
            result = subprocess.run(
                [sys.executable, pipeline.__file__, 'test', '--json'],
                cwd=td, capture_output=True, text=True, timeout=45,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report['demo'], 'passed')
            self.assertEqual(report['assembly'], 'skipped')
            self.assertEqual(len(report['puzzle_der_valid']), 3)
            self.assertFalse(all(report['puzzle_der_valid']))
            self.assertEqual(report['bitcoin_core'], 'not_run')
            self.assertIs(report['full_qsb_validation'], False)
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_strict_caller_cannot_accept_a_skipped_assembly(self):
        with tempfile.TemporaryDirectory() as td:
            result = subprocess.run(
                [sys.executable, pipeline.__file__, 'test', '--json', '--require-assembly'],
                cwd=td, capture_output=True, text=True, timeout=45,
            )
            self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout)['assembly'], 'skipped')

    def test_key_generation_exception_restores_random_sources(self):
        original_urandom = os.urandom
        original_state = random.getstate()
        original_cwd = Path.cwd()
        with mock.patch.object(pipeline.QSBScriptBuilder, 'generate_keys',
                               side_effect=RuntimeError('synthetic key-generation failure')), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, 'synthetic key-generation'):
                pipeline.cmd_test(argparse.Namespace())
        self.assertIs(os.urandom, original_urandom)
        self.assertEqual(random.getstate(), original_state)
        self.assertEqual(Path.cwd(), original_cwd)

    def test_assembly_branch_uses_the_same_transaction_as_search(self):
        # Controlled orchestration only. The output bytes below are not a
        # valid transaction, and no cryptographic acceptance is inferred.
        seen = []
        sighash = pipeline.Transaction.sighash

        def capture(tx, index, script, sighash_type):
            seen.append((tx.version, tx.locktime, index, len(tx.inputs),
                         len(tx.outputs), tx.inputs[index].sequence))
            return sighash(tx, index, script, sighash_type)

        def assembly(args):
            self.assertTrue(seen)
            for entry in seen:
                self.assertEqual(entry, (args.version, args.locktime, 0, 1, 0, args.sequence))
            Path('qsb_raw_tx.hex').write_text('00')
            Path('qsb_solution.json').write_text('{}')

        with mock.patch.object(pipeline, 'puzzle_hash', return_value=(bytes(32), True, 0)), \
                mock.patch.object(pipeline.Transaction, 'sighash', capture), \
                mock.patch.object(pipeline, 'cmd_assemble', side_effect=assembly), \
                contextlib.redirect_stdout(io.StringIO()):
            report = pipeline.cmd_test(argparse.Namespace(require_assembly=True))
        self.assertEqual(report['assembly'], 'passed')
        self.assertIs(report['full_qsb_validation'], False)

    def test_return_without_assembly_outputs_cannot_pass(self):
        with mock.patch.object(pipeline, 'puzzle_hash', return_value=(bytes(32), True, 0)), \
                mock.patch.object(pipeline, 'cmd_assemble', return_value=None), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(FileNotFoundError):
                pipeline.cmd_test(argparse.Namespace())

    def test_exhausted_digest_search_reports_failure(self):
        calls = 0

        def candidates(*args):
            nonlocal calls
            calls += 1
            return (bytes(32), calls == 1, 0)

        with mock.patch.object(pipeline, 'puzzle_hash', side_effect=candidates), \
                mock.patch.object(pipeline, 'cmd_assemble') as assembly, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                pipeline.cmd_test(argparse.Namespace())
        self.assertEqual(caught.exception.code, 1)
        assembly.assert_not_called()


if __name__ == '__main__':
    unittest.main()
