"""Adapter tests use synthetic verifier processes, not Bitcoin Core."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import qsb_verification as verification


PASS = '[flags = 0x0e15] ALL_PRE_TAPROOT                                ... ✅ SUCCESS\n'
REJECT = '[flags = 0x0e15] ALL_PRE_TAPROOT                                ... ❌ ERR_SCRIPT\n'
FOOTER = 'SUCCESS with ALL_PRE_TAPROOT -> consensus-valid, ready for Slipstream.\n'


class VerificationAdapterTests(unittest.TestCase):
    def run_process(self, output, exit_code=0):
        # An external test double confirms argument/file handling and cleanup.
        # It is deliberately named fake_verifier and is never a Core result.
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'fake_verifier'
            path.write_text('#!/usr/bin/env python3\nimport sys\nfrom pathlib import Path\n'
                            'assert Path(sys.argv[1]).read_text() == "00"\n'
                            'assert Path(sys.argv[2]).read_text() == "01"\n'
                            'assert sys.argv[3:] == ["0", "1"]\n'
                            'print("TEST_TEMP_PATH=" + str(Path(sys.argv[1]).parent))\n'
                            f'print({output!r}, end="")\nsys.exit({exit_code})\n')
            path.chmod(0o700)
            result = verification.run_verifier(str(path), b'\x00', b'\x01')
            temp_line = next(line for line in result['stdout'].splitlines()
                             if line.startswith('TEST_TEMP_PATH='))
            self.assertFalse(Path(temp_line.split('=', 1)[1]).exists())
            return result

    def test_exact_success_result_is_accepted(self):
        self.assertTrue(self.run_process(PASS + FOOTER)['passed'])

    def test_zero_exit_with_rejection_is_failure(self):
        self.assertFalse(self.run_process(REJECT + FOOTER)['passed'])

    def test_success_under_weaker_flags_is_not_enough(self):
        weaker = '[flags = 0x0000] NONE (no soft forks) ... ✅ SUCCESS\n'
        self.assertFalse(self.run_process(weaker + REJECT)['passed'])

    def test_unconditional_footer_is_not_a_verification_result(self):
        self.assertFalse(self.run_process(FOOTER)['passed'])

    def test_nonzero_process_exit_overrides_a_success_row(self):
        self.assertFalse(self.run_process(PASS, 1)['passed'])

    def test_conflicting_result_rows_are_rejected(self):
        self.assertFalse(self.run_process(PASS + REJECT)['passed'])

    def test_timeout_removes_temporary_inputs(self):
        paths = []

        def timeout(argv, **kwargs):
            paths.extend([Path(argv[1]), Path(argv[2])])
            raise subprocess.TimeoutExpired(argv, kwargs['timeout'])

        with mock.patch.object(verification.subprocess, 'run', side_effect=timeout):
            with self.assertRaises(subprocess.TimeoutExpired):
                verification.run_verifier('fake_verifier', b'\x00', b'\x01')
        self.assertTrue(paths)
        self.assertFalse(any(path.exists() for path in paths))

    def test_bad_explicit_configuration_is_an_error(self):
        with mock.patch.dict(os.environ, {'QSB_VERIFY': '/nonexistent/qsb-test-verifier'}):
            with self.assertRaises(FileNotFoundError):
                verification.verifier_path()


if __name__ == '__main__':
    unittest.main()
