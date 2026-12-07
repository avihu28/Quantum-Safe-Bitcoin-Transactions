#!/usr/bin/env python3
"""Run local tooling checks and report their exact verification scope as JSON."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
TESTS = ['test_test_isolation', 'test_assemble_exit_status', 'test_template_gate',
         'test_script_number_limits',
         'test_demo_status', 'test_verification_adapter', 'test_verification_gates']


def run_check(name, command, scope, skip_code=None):
    with tempfile.TemporaryDirectory(prefix='qsb-validation-') as td:
        try:
            result = subprocess.run(command, cwd=td, capture_output=True,
                                    text=True, timeout=180)
        except (OSError, subprocess.TimeoutExpired) as error:
            return {'name': name, 'status': 'failed', 'scope': scope, 'detail': str(error)}
    status = 'passed' if result.returncode == 0 else 'failed'
    if skip_code is not None and result.returncode == skip_code:
        status = 'skipped'
    return {'name': name, 'status': status, 'scope': scope,
            'returncode': result.returncode,
            'detail': (result.stdout + result.stderr)[-6000:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-core', action='store_true',
                        help='exit 2 if the relaxed Core input check is skipped')
    args = parser.parse_args()
    checks = []
    for name in TESTS:
        checks.append(run_check(name, [sys.executable, str(ROOT / (name + '.py')), '-v'],
                                'tooling behavior; controlled test doubles are identified in tests'))
    checks.append(run_check('cpu_relaxed', [sys.executable, str(ROOT / 'test_consensus_cpu.py')],
                            'upstream Python interpreter; three puzzle checks relaxed'))
    core = run_check('core_relaxed', [sys.executable, str(ROOT / 'test_bitcoinconsensus.py')],
                     'one script input using Core; three puzzle checks replaced; not full transaction validation',
                     skip_code=77)
    checks.append(core)
    checks.append({'name': 'full_qsb_consensus', 'status': 'not_run',
                   'scope': 'unmodified script, genuine puzzle solutions, complete transaction context',
                   'detail': 'No complete valid QSB puzzle fixture is supplied by this tooling patch.'})
    failed = any(check['status'] == 'failed' for check in checks)
    report = {'tooling_status': 'failed' if failed else 'passed',
              'full_qsb_validation': False, 'checks': checks}
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if failed:
        return 1
    if args.require_core and core['status'] == 'skipped':
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
