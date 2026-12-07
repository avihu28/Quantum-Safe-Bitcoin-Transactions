"""Consensus-number regressions for the three diagnostic interpreters.

Load the actual numeric functions from their AST without executing the expensive
top-level recovery harnesses. These pure functions have no external dependencies.
Core 27.2 independently rejects the public fixture's 20-byte OP_MIN operand.
"""
import ast
from pathlib import Path
import unittest

from bitcoin_tx import QSBScriptBuilder


ROOT = Path(__file__).resolve().parent
CASES = [('test_consensus_cpu.py', 'di'),
         ('test_bitcoinconsensus.py', 'di'),
         ('test_assemble_recovery.py', 'dec_num')]
COMMITMENT = bytes.fromhex('002d20b6f0ede47cee8c8d17008a0e25a8c77451')


def decoders():
    for filename, name in CASES:
        tree = ast.parse((ROOT / filename).read_text())
        nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
        if len(nodes) != 1:
            raise AssertionError(f'expected one {name} in {filename}')
        namespace = {}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), filename, 'exec'), namespace)
        yield filename, namespace[name]


class ScriptNumberLimitTests(unittest.TestCase):
    def test_public_fixture_commitment_is_not_a_script_number(self):
        for filename, decode in decoders():
            with self.subTest(interpreter=filename), self.assertRaisesRegex(ValueError, 'overflow'):
                decode(COMMITMENT)

    def test_five_byte_arithmetic_result_cannot_be_reused_as_operand(self):
        for filename, decode in decoders():
            for value in (b'\x00\x00\x00\x80\x00', b'\x01\x00\x00\x00\x00'):
                with self.subTest(interpreter=filename, value=value.hex()), self.assertRaisesRegex(ValueError, 'overflow'):
                    decode(value)

    def test_four_byte_signed_boundaries_remain_valid(self):
        for filename, decode in decoders():
            for value, expected in [(b'', 0), (b'\x7f', 127), (b'\x81', -1),
                                    (b'\xff\xff\xff\x7f', 2147483647),
                                    (b'\xff\xff\xff\xff', -2147483647)]:
                with self.subTest(interpreter=filename, value=value.hex()):
                    self.assertEqual(decode(value), expected)

    def test_legacy_nonminimal_numbers_are_not_confused_with_overflow(self):
        for filename, decode in decoders():
            for value, expected in [(b'\x80', 0), (b'\x01\x00', 1), (b'\x00'*4, 0)]:
                with self.subTest(interpreter=filename, value=value.hex()):
                    self.assertEqual(decode(value), expected)

    def test_current_builder_roll_reaches_witness_after_all_constant_pushes(self):
        for n, mode in [(150, 'ripemd160'), (140, 'sha256')]:
            with self.subTest(n=n, mode=mode):
                builder = QSBScriptBuilder(n, 8, 1, 7, 2, hash_mode=mode)
                builder.generate_keys()
                lock = builder.build_full_script(*[bytes.fromhex(f'300602010102010{s}01') for s in (1, 2, 3)])
                p, pushes, pin_checks = 0, [], 0
                while p < len(lock):
                    op = lock[p]; p += 1
                    if op <= 75:
                        value = lock[p:p+op]; p += op
                        if pin_checks == 2: pushes.append(value)
                    elif op == 0xad: pin_checks += 1
                    elif op == 0x7a:
                        # The last push is the ROLL operand itself, consumed first.
                        depth = int.from_bytes(pushes.pop(), 'little')
                        self.assertEqual(len(pushes), 2*n + 2)
                        self.assertEqual(depth, len(pushes))
                        break
                else:
                    self.fail('no first-round ROLL found')


if __name__ == '__main__':
    unittest.main()
