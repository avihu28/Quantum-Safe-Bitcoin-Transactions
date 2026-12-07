"""The demo must never replace a caller's QSB state or transaction artifacts.

Only synthetic files are used. The fast tests control search and assembly,
not production cryptographic verification. A separate subprocess test runs
the actual demo path without test doubles.
"""

import argparse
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

import qsb_pipeline as pipeline


SCRIPT = Path(pipeline.__file__).resolve()
ARTIFACTS = (
    'qsb_state.json',
    'qsb_solution.json',
    'qsb_raw_tx.hex',
    'qsb_scriptpubkey.hex',
)


class TestDemoFileIsolation(unittest.TestCase):
    def setUp(self):
        self.previous_cwd = Path.cwd()
        self.directory = tempfile.TemporaryDirectory(prefix='qsb-caller-test-')
        self.addCleanup(self.directory.cleanup)
        self.caller = Path(self.directory.name).resolve()
        os.chdir(self.caller)
        self.addCleanup(os.chdir, self.previous_cwd)
        self.demo_directories = []

    def seed_caller_files(self):
        originals = {}
        for name in ARTIFACTS:
            data = ('synthetic caller data: ' + name + '\n').encode()
            Path(name).write_bytes(data)
            originals[name] = data
        return originals

    def assert_preserved(self, originals):
        self.assertEqual(Path.cwd(), self.caller)
        self.assertEqual(set(os.listdir('.')), set(originals))
        for name, data in originals.items():
            self.assertEqual(Path(name).read_bytes(), data, name)

    def demo_assembler(self, args):
        directory = Path.cwd()
        self.demo_directories.append(directory)
        state = json.loads(Path(pipeline.STATE_FILE).read_text())
        self.assertEqual(state['config'], 'test')
        for name in ARTIFACTS[1:]:
            Path(name).write_text('synthetic demo output\n')
        Path('qsb_raw_tx.hex').write_text('00')
        Path('qsb_solution.json').write_text('{}')

    def run_fast_demo(self, assembler):
        # Force the assembly branch to check filesystem behavior only.
        # These are test doubles, not valid signatures or a consensus test.
        easy_hash = (b'\x30' + bytes(31), True, 0)
        with mock.patch.object(pipeline, 'puzzle_hash', return_value=easy_hash), \
                mock.patch.object(pipeline, 'cmd_assemble', side_effect=assembler), \
                contextlib.redirect_stdout(io.StringIO()):
            return pipeline.cmd_test(argparse.Namespace())

    def assert_demo_cleaned(self):
        self.assertTrue(self.demo_directories)
        for directory in self.demo_directories:
            self.assertNotEqual(directory, self.caller)
            self.assertFalse(directory.exists())

    def test_existing_files_survive_success(self):
        originals = self.seed_caller_files()
        self.run_fast_demo(self.demo_assembler)
        self.assert_preserved(originals)
        self.assert_demo_cleaned()

    def test_empty_directory_stays_empty(self):
        self.run_fast_demo(self.demo_assembler)
        self.assert_preserved({})
        self.assert_demo_cleaned()

    def test_existing_files_survive_exception(self):
        originals = self.seed_caller_files()

        def fail(args):
            self.demo_assembler(args)
            raise RuntimeError('synthetic assembly failure')

        with self.assertRaisesRegex(RuntimeError, 'synthetic assembly failure'):
            self.run_fast_demo(fail)
        self.assert_preserved(originals)
        self.assert_demo_cleaned()

    def test_existing_files_survive_system_exit(self):
        originals = self.seed_caller_files()

        def stop(args):
            self.demo_assembler(args)
            raise SystemExit(7)

        with self.assertRaises(SystemExit) as caught:
            self.run_fast_demo(stop)
        self.assertEqual(caught.exception.code, 7)
        self.assert_preserved(originals)
        self.assert_demo_cleaned()

    def test_existing_files_survive_keyboard_interrupt(self):
        originals = self.seed_caller_files()

        def interrupt(args):
            self.demo_assembler(args)
            raise KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            self.run_fast_demo(interrupt)
        self.assert_preserved(originals)
        self.assert_demo_cleaned()

    def test_caller_state_symlink_and_target_are_untouched(self):
        with tempfile.TemporaryDirectory(prefix='qsb-target-test-') as directory:
            target = Path(directory) / 'synthetic_state.json'
            original = b'synthetic external state; no real keys\n'
            target.write_bytes(original)
            link = Path(pipeline.STATE_FILE)
            link.symlink_to(target)
            self.run_fast_demo(self.demo_assembler)
            self.assertTrue(link.is_symlink())
            self.assertEqual(target.read_bytes(), original)
            self.assertEqual(Path.cwd(), self.caller)
            self.assert_demo_cleaned()

    def test_repeated_runs_get_distinct_disposable_directories(self):
        originals = self.seed_caller_files()
        self.run_fast_demo(self.demo_assembler)
        self.run_fast_demo(self.demo_assembler)
        self.assertEqual(len(set(self.demo_directories)), 2)
        self.assert_preserved(originals)
        self.assert_demo_cleaned()

    def test_cli_preserves_existing_files_without_test_doubles(self):
        originals = self.seed_caller_files()
        # File isolation is required regardless of the demo exit status.
        subprocess.run(
            [sys.executable, str(SCRIPT), 'test'], cwd=self.caller,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=45, check=False,
        )
        self.assert_preserved(originals)


if __name__ == '__main__':
    unittest.main()
