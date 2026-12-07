"""Process adapter for the repository's diagnostic qsb_verify executable.

Its exit status alone is insufficient: the upstream Rust program returns zero
after printing rejected flag combinations too. Require the precise successful
ALL_PRE_TAPROOT result row, not its unconditional interpretation footer.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


RESULT = re.compile(r'^\[flags = 0x[0-9a-fA-F]+\]\s+ALL_PRE_TAPROOT\s+\.\.\.\s+✅ SUCCESS\s*$')


def verifier_path():
    configured = os.environ.get('QSB_VERIFY')
    if configured:
        resolved = shutil.which(configured)
        if not resolved:
            raise FileNotFoundError('QSB_VERIFY does not name an executable')
        return str(Path(resolved).resolve())
    bundled = Path(__file__).resolve().parents[1] / 'verifier/target/release/qsb_verify'
    if bundled.is_file() and os.access(bundled, os.X_OK):
        return str(bundled)
    return shutil.which('qsb_verify')


def run_verifier(executable, spending_tx, funding_tx, vout=0, input_index=1, timeout=60):
    """Check one script input; this does not validate all inputs or UTXO linkage."""
    with tempfile.TemporaryDirectory(prefix='qsb-core-check-') as td:
        directory = Path(td)
        spend = directory / 'spend.hex'
        fund = directory / 'fund.hex'
        spend.write_text(spending_tx.hex())
        fund.write_text(funding_tx.hex())
        result = subprocess.run(
            [executable, str(spend), str(fund), str(vout), str(input_index)],
            capture_output=True, text=True, timeout=timeout,
        )
    rows = [line for line in result.stdout.splitlines()
            if re.match(r'^\[flags = 0x[0-9a-fA-F]+\]\s+ALL_PRE_TAPROOT\s+\.\.\.', line)]
    passed = result.returncode == 0 and len(rows) == 1 and RESULT.fullmatch(rows[0]) is not None
    return {'passed': passed, 'returncode': result.returncode,
            'stdout': result.stdout, 'stderr': result.stderr}
