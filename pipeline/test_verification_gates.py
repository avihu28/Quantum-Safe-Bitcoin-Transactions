"""Failure propagation tests. External verifier outputs here are test doubles."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import test_bitcoinconsensus as core_gate
import verify_tooling


class CoreGateTests(unittest.TestCase):
    def test_missing_dependency_is_explicit_skip(self):
        with mock.patch.object(core_gate, 'verifier_path', return_value=None), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(core_gate.main(), 77)
        self.assertIn('SKIP:', output.getvalue())

    def exercise_wrapper(self, result_line):
        with tempfile.TemporaryDirectory() as td:
            verifier = Path(td) / 'fake_verifier'
            verifier.write_text('#!/usr/bin/env python3\n' + f'print({result_line!r})\n')
            verifier.chmod(0o700)
            env = dict(os.environ, QSB_VERIFY=str(verifier))
            result = subprocess.run([sys.executable, core_gate.__file__],
                                    cwd=td, env=env, capture_output=True,
                                    text=True, timeout=60)
            self.assertEqual(set(p.name for p in Path(td).iterdir()), {'fake_verifier'})
            return result

    def test_wrapper_propagates_verifier_rejection(self):
        result = self.exercise_wrapper('[flags = 0x0e15] ALL_PRE_TAPROOT ... ❌ ERR_SCRIPT')
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn('RELAXED_CORE_INPUT_CHECK: FAIL', result.stdout)

    def test_wrapper_accepts_adapter_success_without_claiming_full_validation(self):
        result = self.exercise_wrapper('[flags = 0x0e15] ALL_PRE_TAPROOT ... ✅ SUCCESS')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('Full QSB transaction validation was NOT performed.', result.stdout)


class VerificationRunnerTests(unittest.TestCase):
    def run_report(self, core_status, argv=(), failed_test=None):
        def result(name, command, scope, skip_code=None):
            status = core_status if name == 'core_relaxed' else 'passed'
            if name == failed_test:
                status = 'failed'
            return {'name': name, 'status': status, 'scope': scope}

        with mock.patch.object(verify_tooling, 'run_check', side_effect=result), \
                mock.patch.object(sys, 'argv', ['verify_tooling.py', *argv]), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            code = verify_tooling.main()
        return code, json.loads(output.getvalue())

    def test_required_core_skip_is_not_success(self):
        code, report = self.run_report('skipped', ['--require-core'])
        self.assertEqual(code, 2)
        self.assertIs(report['full_qsb_validation'], False)

    def test_one_failed_check_fails_the_whole_suite(self):
        code, report = self.run_report('skipped', failed_test='test_demo_status')
        self.assertEqual(code, 1)
        self.assertEqual(report['tooling_status'], 'failed')

    def test_relaxed_core_pass_does_not_claim_full_validation(self):
        code, report = self.run_report('passed', ['--require-core'])
        self.assertEqual(code, 0)
        self.assertIs(report['full_qsb_validation'], False)
        full = next(check for check in report['checks'] if check['name'] == 'full_qsb_consensus')
        self.assertEqual(full['status'], 'not_run')


if __name__ == '__main__':
    unittest.main()
