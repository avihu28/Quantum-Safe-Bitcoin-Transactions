"""
Bitcoin transaction construction and legacy sighash computation for QSB.
Handles: serialization, FindAndDelete, sighash, script building.
"""

import struct
import hashlib
from secp256k1 import (
    sha256d, ripemd160, hash160,
    compress_pubkey, point_mul, G, N,
    ecdsa_sign, ecdsa_recover, encode_der_sig, is_valid_der_sig,
    modinv, int_to_der_int
)
import os


# ============================================================
# Script opcodes
# ============================================================

OP_0 = 0x00
OP_PUSHDATA1 = 0x4c
OP_PUSHDATA2 = 0x4d
OP_1 = 0x51
OP_2 = 0x52
OP_16 = 0x60
OP_DUP = 0x76
OP_SWAP = 0x7c
OP_2ROLL = 0x72  # OP_2 (0x52) OP_ROLL actually = OP_2 then OP_ROLL
OP_ROLL = 0x7a
OP_OVER = 0x78
OP_MIN = 0xa3
OP_ADD = 0x93
OP_CHECKSIG = 0xac
OP_CHECKSIGVERIFY = 0xad
OP_CHECKMULTISIG = 0xae
OP_CHECKMULTISIGVERIFY = 0xaf
OP_RIPEMD160_OP = 0xa6
OP_SHA256_OP = 0xa8
OP_HASH160 = 0xa9
OP_EQUALVERIFY = 0x88
OP_IF = 0x63
OP_ENDIF = 0x68


def push_data(data):
    """Create push opcode(s) for arbitrary data"""
    n = len(data)
    if n == 0:
        return bytes([OP_0])
    elif n <= 75:
        return bytes([n]) + data
    elif n <= 255:
        return bytes([OP_PUSHDATA1, n]) + data
    elif n <= 65535:
        return bytes([OP_PUSHDATA2]) + struct.pack('<H', n) + data
    else:
        raise ValueError(f"Data too large: {n}")

def push_number(n):
    """Push a small number onto the stack"""
    if n == 0:
        return bytes([OP_0])
    elif 1 <= n <= 16:
        return bytes([OP_1 + n - 1])
    else:
        # Encode as minimal push
        if n < 0:
            raise ValueError("Negative numbers not supported here")
        b = n.to_bytes((n.bit_length() + 7) // 8, 'little')
        if b[-1] & 0x80:
            b += b'\x00'
        return push_data(b)


# ============================================================
# Transaction structure
# ============================================================

class TxIn:
    def __init__(self, txid, vout, script_sig=b'', sequence=0xffffffff):
        self.txid = txid  # 32 bytes, internal byte order
        self.vout = vout
        self.script_sig = script_sig
        self.sequence = sequence
    
    def serialize(self):
        return (
            self.txid +
            struct.pack('<I', self.vout) +
            serialize_varint(len(self.script_sig)) +
            self.script_sig +
            struct.pack('<I', self.sequence)
        )

class TxOut:
    def __init__(self, value, script_pubkey):
        self.value = value
        self.script_pubkey = script_pubkey
    
    def serialize(self):
        return (
            struct.pack('<q', self.value) +
            serialize_varint(len(self.script_pubkey)) +
            self.script_pubkey
        )

class Transaction:
    def __init__(self, version=1, locktime=0):
        self.version = version
        self.inputs = []
        self.outputs = []
        self.locktime = locktime
    
    def add_input(self, txin):
        self.inputs.append(txin)
    
    def add_output(self, txout):
        self.outputs.append(txout)
    
    def serialize(self):
        result = struct.pack('<I', self.version)
        result += serialize_varint(len(self.inputs))
        for inp in self.inputs:
            result += inp.serialize()
        result += serialize_varint(len(self.outputs))
        for out in self.outputs:
            result += out.serialize()
        result += struct.pack('<I', self.locktime)
        return result
    
    def sighash(self, input_index, script_code, sighash_type=0x01):
        """
        Compute legacy sighash for input at input_index.
        script_code should already have FindAndDelete applied.
        """
        # Copy transaction
        tx_copy = Transaction(self.version, self.locktime)
        
        for i, inp in enumerate(self.inputs):
            if i == input_index:
                new_inp = TxIn(inp.txid, inp.vout, script_code, inp.sequence)
            else:
                new_inp = TxIn(inp.txid, inp.vout, b'', inp.sequence)
            
            # Handle SIGHASH_ANYONECANPAY
            if sighash_type & 0x80:
                if i != input_index:
                    continue
            
            # Handle SIGHASH_NONE / SIGHASH_SINGLE sequence
            base = sighash_type & 0x1f
            if base == 0x02 or base == 0x03:  # NONE or SINGLE
                if i != input_index:
                    new_inp.sequence = 0
            
            tx_copy.add_input(new_inp)
        
        # Handle outputs
        base = sighash_type & 0x1f
        if base == 0x02:  # SIGHASH_NONE
            pass  # no outputs
        elif base == 0x03:  # SIGHASH_SINGLE
            if input_index >= len(self.outputs):
                # SIGHASH_SINGLE bug. Bitcoin Core returns uint256::ONE, whose
                # raw little-endian bytes (01 00 .. 00) are fed to secp256k1's
                # msg32 and read BIG-ENDIAN — i.e. the message scalar is 2**248,
                # NOT the integer 1. Using 1 here makes every dummy pubkey be
                # recovered against the wrong message and fail under real Bitcoin
                # Core consensus (confirmed via libbitcoinconsensus).
                return 1 << 248
            for i in range(input_index + 1):
                if i < input_index:
                    tx_copy.add_output(TxOut(-1, b''))
                else:
                    tx_copy.add_output(self.outputs[i])
        else:  # SIGHASH_ALL
            for out in self.outputs:
                tx_copy.add_output(out)
        
        serialized = tx_copy.serialize() + struct.pack('<I', sighash_type)
        return int.from_bytes(sha256d(serialized), 'big')


def serialize_varint(n):
    if n < 0xfd:
        return bytes([n])
    elif n <= 0xffff:
        return b'\xfd' + struct.pack('<H', n)
    elif n <= 0xffffffff:
        return b'\xfe' + struct.pack('<I', n)
    else:
        return b'\xff' + struct.pack('<Q', n)


# ============================================================
# FindAndDelete
# ============================================================

def find_and_delete(script, sig_data):
    """
    Bitcoin Core-compatible FindAndDelete.

    Removes all occurrences of push_data(sig_data) from script, but ONLY
    when the pattern aligns with an opcode boundary. Bitcoin Core's
    implementation uses GetOp to iterate over opcodes and only removes
    the pattern when it matches at the current pc position (between opcodes):

        iterator pc = begin();
        opcodetype opcode;
        do {
            while (end() - pc >= (long)b.size()
                   && memcmp(&pc[0], &b[0], b.size()) == 0) {
                pc = erase(pc, pc + b.size());
                ++nFound;
            }
        } while (GetOp(pc, opcode));

    The outer `do-while` advances past one opcode per iteration via GetOp.
    The inner `while` greedily removes all consecutive matches at pc.

    This matters because a naive byte-level scan can remove a pattern that
    appears INSIDE a data push, which Bitcoin Core does not. For our QSB
    scheme the pattern is always `push_data(sig)` which starts with the
    1-byte push opcode 0x09 (for 9-byte sigs); matches inside a push would
    be highly improbable but we stay correct to avoid consensus divergence.
    """
    pattern = push_data(sig_data)
    result = bytearray()
    pc = 0
    script_len = len(script)

    while pc < script_len:
        # Inner loop: while pattern matches at pc, skip it
        while (script_len - pc >= len(pattern)
               and script[pc:pc + len(pattern)] == pattern):
            pc += len(pattern)

        if pc >= script_len:
            break

        # Emit one opcode's worth of bytes, advancing pc past it
        op = script[pc]
        if op == 0 or (0x51 <= op <= 0x60) or op > 0x60:
            # Non-push opcode (or OP_0 / OP_1..OP_16): 1 byte
            result.append(op)
            pc += 1
        elif 1 <= op <= 0x4b:
            # Direct push of `op` bytes
            end = pc + 1 + op
            if end > script_len:
                # Malformed: copy rest and stop
                result += script[pc:script_len]
                pc = script_len
            else:
                result += script[pc:end]
                pc = end
        elif op == 0x4c:  # OP_PUSHDATA1
            if pc + 1 >= script_len:
                result += script[pc:script_len]
                pc = script_len
            else:
                sz = script[pc + 1]
                end = pc + 2 + sz
                if end > script_len:
                    result += script[pc:script_len]
                    pc = script_len
                else:
                    result += script[pc:end]
                    pc = end
        elif op == 0x4d:  # OP_PUSHDATA2
            if pc + 2 >= script_len:
                result += script[pc:script_len]
                pc = script_len
            else:
                sz = script[pc + 1] | (script[pc + 2] << 8)
                end = pc + 3 + sz
                if end > script_len:
                    result += script[pc:script_len]
                    pc = script_len
                else:
                    result += script[pc:end]
                    pc = end
        elif op == 0x4e:  # OP_PUSHDATA4
            if pc + 4 >= script_len:
                result += script[pc:script_len]
                pc = script_len
            else:
                sz = (script[pc + 1] | (script[pc + 2] << 8)
                      | (script[pc + 3] << 16) | (script[pc + 4] << 24))
                end = pc + 5 + sz
                if end > script_len:
                    result += script[pc:script_len]
                    pc = script_len
                else:
                    result += script[pc:end]
                    pc = end
        else:
            # Should be unreachable given the conditions above, but be safe
            result.append(op)
            pc += 1

    return bytes(result)


# ============================================================
# 9-byte minimum DER signatures
# ============================================================

# secp256k1 curve field prime
_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
_B = 7

def _valid_small_r_values():
    """
    Find r values in [1, 127] that are valid x-coordinates on secp256k1.
    y^2 = x^3 + 7 mod P must have a solution.
    Returns a list of valid r values.
    """
    valid = []
    for r in range(1, 128):
        y_sq = (pow(r, 3, _P) + _B) % _P
        y = pow(y_sq, (_P + 1) // 4, _P)
        if pow(y, 2, _P) == y_sq:
            valid.append(r)
    return valid

def _encode_9byte_sig(r, s, sighash=0x03):
    """
    Encode a 9-byte minimum DER signature.
    r and s must be in [1, 127].
    Format: 30 06 02 01 <r> 02 01 <s> <sighash>
    """
    assert 1 <= r <= 127, f"r={r} out of range"
    assert 1 <= s <= 127, f"s={s} out of range"
    return bytes([0x30, 0x06, 0x02, 0x01, r, 0x02, 0x01, s, sighash])


# ============================================================
# Stack model — computes OP_ROLL positions from the ACTUAL modeled stack
# instead of hand-derived formulas. The original build_round_script formulas
# were off by one (they omitted the OP_0 CHECKMULTISIG dummy and used a fixed
# commitment gap n+1 that must actually shrink to n+1-i per iteration) and did
# not account for cross-round drift (round 2's depths depend on what round 1
# leaves on the stack; round 1 ends in CHECKMULTISIGVERIFY and leaves no result).
# Threading this model through the whole script makes every position correct by
# construction.
# ============================================================

class _StackModel:
    """Models the script stack (index -1 = top). Tokens are opaque labels."""
    def __init__(self):
        self.s = []                       # bottom .. top

    def push(self, tok):
        self.s.append(tok)

    def depth(self, tok):
        """0 = top."""
        for k in range(len(self.s) - 1, -1, -1):
            if self.s[k] == tok:
                return len(self.s) - 1 - k
        raise KeyError(tok)

    def deepest_dummy(self, rnd):
        """Depth of the deepest remaining dummy of round `rnd` (for OP_MIN sanitize)."""
        best = -1
        for k in range(len(self.s)):
            t = self.s[k]
            if isinstance(t, tuple) and len(t) == 3 and t[0] == 'D' and t[1] == rnd:
                best = max(best, len(self.s) - 1 - k)
        return best

    def roll(self, d):
        """OP_ROLL semantics (the count has already been popped): move the item
        at depth d to the top."""
        i = len(self.s) - 1 - d
        self.s.append(self.s.pop(i))

    def pop(self, k=1):
        for _ in range(k):
            self.s.pop()


# ============================================================
# QSB Script Builder
# ============================================================

class QSBScriptBuilder:
    """Build the locking script for QSB"""
    
    def __init__(self, n=150, t1_signed=8, t1_bonus=0, t2_signed=8, t2_bonus=0, hash_mode='ripemd160'):
        self.n = n
        self.t1_signed = t1_signed
        self.t1_bonus = t1_bonus
        self.t2_signed = t2_signed
        self.t2_bonus = t2_bonus
        self.hash_mode = hash_mode  # 'ripemd160', 'sha256', 'sha256_double'
        
        # Generate HORS secrets and commitments
        self.hors_secrets = []  # [round][index] = 20 bytes
        self.hors_commitments = []  # [round][index] = 20 bytes
        
        # Generate dummy sig data
        self.dummy_sigs = []  # [round][index] = 9 bytes
        
        # Pinning sig (will be set)
        self.pin_sig_nonce = None
        self.pin_privkey = None
        
        # Round sigs
        self.round_sig_nonce = []  # [round] = sig bytes
        self.round_privkeys = []  # [round] = privkey int
        
    def generate_keys(self):
        """Generate all keys and commitments"""
        # Precompute valid small r values for 9-byte sigs
        small_r_values = _valid_small_r_values()
        
        for r in range(2):
            # HORS
            secrets_r = []
            commits_r = []
            for i in range(self.n):
                secret = os.urandom(20)
                commitment = hash160(secret)
                secrets_r.append(secret)
                commits_r.append(commitment)
            self.hors_secrets.append(secrets_r)
            self.hors_commitments.append(commits_r)
            
            # Dummy sigs: 9-byte minimum using SIGHASH_SINGLE bug (z=1)
            # Format: 30 06 02 01 <r> 02 01 <s> 03
            # r must be a valid x-coordinate on secp256k1 (1-127)
            # s can be any value 1-127
            # Pubkey is recovered from (r, s, z=1)
            dummy_sigs_r = []
            for i in range(self.n):
                # Enumerate unique (r_val, s_val) pairs per round
                # Offset by round to avoid collisions between rounds
                pair_idx = i + r * self.n
                r_val = small_r_values[pair_idx % len(small_r_values)]
                s_val = 1 + (pair_idx // len(small_r_values)) % 127
                sig = _encode_9byte_sig(r_val, s_val, sighash=0x03)
                # Verify uniqueness within this round
                assert sig not in dummy_sigs_r, f"Duplicate sig at round {r}, index {i}"
                dummy_sigs_r.append(sig)
            self.dummy_sigs.append(dummy_sigs_r)
        
        # Pinning key (not used for signing — just a placeholder)
        self.pin_privkey = int.from_bytes(os.urandom(32), 'big') % N
        
        # Round keys (not used for signing)
        for r in range(2):
            privkey = int.from_bytes(os.urandom(32), 'big') % N
            self.round_privkeys.append(privkey)
    
    def _puzzle_hash_ops(self):
        """Return the hash opcodes for the puzzle, based on hash_mode.
        
        'ripemd160':     OP_RIPEMD160 (1 op)
        'sha256':        OP_SHA256 (1 op)  
        'sha256_double': OP_IF OP_SHA256 OP_ENDIF OP_SHA256 (+3 ops)
            bit=0: SHA256(key), bit=1: SHA256(SHA256(key))
        """
        if self.hash_mode == 'ripemd160':
            return bytes([OP_RIPEMD160_OP])
        elif self.hash_mode == 'sha256':
            return bytes([OP_SHA256_OP])
        elif self.hash_mode == 'sha256_double':
            # Witness provides a bit; if 1, pre-hash with SHA256
            # OP_IF OP_SHA256 OP_ENDIF then OP_SHA256 always
            return bytes([OP_IF, OP_SHA256_OP, OP_ENDIF, OP_SHA256_OP])
        else:
            raise ValueError(f"Unknown hash_mode: {self.hash_mode}")
    
    def _puzzle_hash_op_count(self):
        """Number of non-push opcodes added by the puzzle hash."""
        if self.hash_mode in ('ripemd160', 'sha256'):
            return 1
        elif self.hash_mode == 'sha256_double':
            return 4  # OP_IF + OP_SHA256 + OP_ENDIF + OP_SHA256
        else:
            raise ValueError(f"Unknown hash_mode: {self.hash_mode}")


    def build_pinning_script(self, sig_nonce_bytes):
        """Build the pinning section.
        
        Single hash (sha256/ripemd160): 5 ops.
          Witness: <key_puzzle> <key_nonce>
        
        Double hash (sha256_double): 9 ops.
          Witness: <key_puzzle> <hash_choice> <key_nonce>
          Stack after OVER+CHECKSIGVERIFY: key_puzzle hash_choice key_nonce
          SWAP brings hash_choice to top for IF.
        """
        script = push_data(sig_nonce_bytes)  # hardcoded sig
        script += bytes([OP_OVER])           # 1: copy key_nonce
        script += bytes([OP_CHECKSIGVERIFY]) # 2: verify (sig_nonce, key_nonce)
        if self.hash_mode == 'sha256_double':
            # Stack: key_puzzle hash_choice key_nonce
            script += bytes([OP_SWAP])       # 3: → key_puzzle key_nonce hash_choice
            script += bytes([OP_IF])         # 4: consume hash_choice
            script += bytes([OP_SHA256_OP])  # 5: pre-hash key_nonce (only if bit=1)
            script += bytes([OP_ENDIF])      # 6
            script += bytes([OP_SHA256_OP])  # 7: always hash → sig_puzzle
            script += bytes([OP_SWAP])       # 8: get key_puzzle on top
            script += bytes([OP_CHECKSIGVERIFY])  # 9: verify (sig_puzzle, key_puzzle)
        elif self.hash_mode == 'sha256':
            script += bytes([OP_SHA256_OP])      # 3: key_nonce → sig_puzzle
            script += bytes([OP_SWAP])           # 4: get key_puzzle on top
            script += bytes([OP_CHECKSIGVERIFY]) # 5: verify (sig_puzzle, key_puzzle)
        else:  # ripemd160
            script += bytes([OP_RIPEMD160_OP])   # 3: key_nonce → sig_puzzle
            script += bytes([OP_SWAP])           # 4: get key_puzzle on top
            script += bytes([OP_CHECKSIGVERIFY]) # 5: verify (sig_puzzle, key_puzzle)
        return script

    # ---- round parameter helpers (corrected stack-model path) ----
    def _round_t(self, round_idx):
        t_signed = self.t1_signed if round_idx == 0 else self.t2_signed
        t_bonus = self.t1_bonus if round_idx == 0 else self.t2_bonus
        return t_signed, t_bonus, t_signed + t_bonus

    def _canonical_subset(self, round_idx):
        """Any valid t_total distinct pool indices; used to build the
        (subset-independent) locking script."""
        _, _, t_total = self._round_t(round_idx)
        return list(range(t_total))

    def _seed_witness(self, m, round_idx):
        """Push this round's witness tokens (bottom..top): kp, kn, pubs, pres, idxs.
        Matches cmd_assemble's witness order."""
        t_signed, _, t_total = self._round_t(round_idx)
        R = round_idx
        m.push(('kp', R)); m.push(('kn', R))
        for j in range(t_total - 1, -1, -1): m.push(('pub', R, j))
        for j in range(t_signed - 1, -1, -1): m.push(('pre', R, j))
        for j in range(t_total - 1, -1, -1): m.push(('idx', R, j))

    def _model_pinning(self, m):
        """Model the pinning stage's net stack effect: it consumes key_puzzle and
        key_nonce (the pinning witness) and leaves nothing."""
        m.pop(2)

    def _emit_round(self, m, round_idx, sig_nonce_bytes, subset, terminal):
        """Emit one round's script bytes for a SINGLE-HASH puzzle (ripemd160 or
        sha256), computing every OP_ROLL position from the live stack model `m`
        (which must already hold this round's witness block and everything below
        it). Returns (script_bytes, idxvals) where idxvals are the per-selection
        witness index numbers for `subset`.

        `terminal` selects the digest-binding opcode. Legacy consensus only
        checks the TOP stack item at script end, so a non-terminal round (one
        with another round emitted above it) MUST end in OP_CHECKMULTISIGVERIFY:
        VERIFY aborts on a false multisig and leaves nothing, so the round's
        binding is enforced AND no stale result is left buried under the next
        round. The single terminal round keeps plain OP_CHECKMULTISIG, whose
        result IS the script's result on top. Because the shared model records
        whether a result was left, every later OP_ROLL depth is recomputed
        correctly by construction — do not hand-adjust offsets."""
        if self.hash_mode not in ('ripemd160', 'sha256'):
            raise ValueError("_emit_round supports single-hash modes only; "
                             "hash_mode=%r uses the legacy path" % self.hash_mode)
        hashop = OP_RIPEMD160_OP if self.hash_mode == 'ripemd160' else OP_SHA256_OP
        n = self.n
        R = round_idx
        t_signed, t_bonus, t_total = self._round_t(round_idx)
        out = bytearray()
        # --- round data pushes ---
        for p in range(n - 1, -1, -1):
            out += push_data(self.hors_commitments[R][p]); m.push(('C', R, p))
        for p in range(n - 1, -1, -1):
            out += push_data(self.dummy_sigs[R][p]); m.push(('D', R, p))
        out += bytes([OP_0]); m.push(('zero', R))
        out += push_data(sig_nonce_bytes); m.push(('signonce', R))
        idxvals = []
        # --- signed selections (9 opcodes each) ---
        for i in range(t_signed):
            tgt = subset[i]
            A = m.depth(('idx', R, i)); m.roll(A); m.pop(1); m.push(('iv', R, i))
            san = m.deepest_dummy(R)
            m.push(('iv', R, i))                                  # OP_DUP
            m.pop(1); dc = m.depth(('C', R, tgt)); m.roll(dc)     # OP_ADD + OP_ROLL (commitment)
            D = m.depth(('pre', R, i)); m.roll(D)                 # preimage fetch
            m.pop(2)                                              # OP_HASH160 + OP_EQUALVERIFY
            m.pop(1); dd = m.depth(('D', R, tgt)); m.roll(dd)     # OP_ROLL (dummy)
            gap = dc - dd; idxvals.append(dd)
            out += push_number(A) + bytes([OP_ROLL])
            out += push_number(san) + bytes([OP_MIN])
            out += bytes([OP_DUP])
            out += push_number(gap) + bytes([OP_ADD, OP_ROLL])
            out += push_number(D) + bytes([OP_ROLL])
            out += bytes([OP_HASH160, OP_EQUALVERIFY, OP_ROLL])
        # --- bonus selections (3 opcodes each) ---
        for bi in range(t_bonus):
            j = t_signed + bi; tgt = subset[j]
            A = m.depth(('idx', R, j)); m.roll(A); m.pop(1); m.push(('iv', R, j))
            san = m.deepest_dummy(R)
            m.pop(1); dd = m.depth(('D', R, tgt)); m.roll(dd); idxvals.append(dd)
            out += push_number(A) + bytes([OP_ROLL])
            out += push_number(san) + bytes([OP_MIN])
            out += bytes([OP_ROLL])
        # --- puzzle: ROLL key_nonce, DUP, HASH, ROLL key_puzzle, CHECKSIGVERIFY ---
        pk = m.depth(('kn', R)); m.roll(pk); m.push(('kn', R)); m.pop(1); m.push(('sp', R))
        pp = m.depth(('kp', R)); m.roll(pp); m.pop(2)
        out += push_number(pk) + bytes([OP_ROLL, OP_DUP, hashop])
        out += push_number(pp) + bytes([OP_ROLL, OP_CHECKSIGVERIFY])
        # --- CHECKMULTISIG (t+1)-of-(t+1): pubkeys = t_total dummy pubs + key_nonce,
        #     rolled so their order matches the gathered dummy-sig order. ---
        mval = t_total + 1
        out += push_number(mval); m.push(('M', R))
        for tok in [('kn', R)] + [('pub', R, j) for j in range(t_total)]:
            d = m.depth(tok); m.roll(d); out += push_number(d) + bytes([OP_ROLL])
        out += push_number(mval); m.push(('N', R))
        out += bytes([OP_CHECKMULTISIG if terminal else OP_CHECKMULTISIGVERIFY])
        # CHECKMULTISIG(VERIFY) pops: N-value + N pubkeys + M-value + M sigs + dummy
        m.pop(2 * (t_total + 1) + 3)
        # Only plain CHECKMULTISIG leaves a result; VERIFY aborts-or-leaves-nothing.
        # Not pushing it here is what re-threads every downstream OP_ROLL depth.
        if terminal:
            m.push(('cms', R))
        return bytes(out), idxvals

    def compute_witness_indices(self, subsets):
        """Given the chosen subsets {0:[...], 1:[...]}, return the model-derived
        witness index numbers {0:[...], 1:[...]} the corrected selection loop
        expects. Replays the same model build_full_script uses. Single-hash only."""
        m = _StackModel()
        self._seed_witness(m, 1)
        self._seed_witness(m, 0)
        m.push(('pin_kp',)); m.push(('pin_kn',))
        self._model_pinning(m)
        _, iv0 = self._emit_round(m, 0, b'\x30\x06\x02\x01\x01\x02\x01\x01\x01', subsets[0],
                                  terminal=False)
        _, iv1 = self._emit_round(m, 1, b'\x30\x06\x02\x01\x01\x02\x01\x01\x01', subsets[1],
                                  terminal=True)
        return {0: iv0, 1: iv1}

    def build_round_script(self, round_idx, sig_nonce_bytes):
        """Build a single round's script. Single-hash modes use the corrected
        stack model IN ISOLATION (fresh stack); sha256_double uses the legacy
        path. For a consensus-valid two-round lock use build_full_script, which
        threads a shared model so round 2's positions account for round 1.

        The lock has exactly two digest rounds, so round 0 is never terminal:
        it must end in OP_CHECKMULTISIGVERIFY here exactly as build_full_script
        emits it, or the exporter's prefix invariant (pinning + round 0 ==
        full_script[:offset]) breaks by one byte and every offset it derives is
        untrustworthy."""
        if self.hash_mode in ('ripemd160', 'sha256'):
            m = _StackModel()
            self._seed_witness(m, round_idx)
            script, _ = self._emit_round(m, round_idx, sig_nonce_bytes,
                                         self._canonical_subset(round_idx),
                                         terminal=(round_idx == 1))
            return script
        return self._build_round_script_legacy(round_idx, sig_nonce_bytes)

    def _build_round_script_legacy(self, round_idx, sig_nonce_bytes):
        """LEGACY hand-formula round builder. Retained ONLY for hash_mode
        'sha256_double' (Config D), which is over-budget/deprecated and NOT
        consensus-corrected — its selection positions still carry the original
        off-by-one. Single-hash modes go through the corrected stack model
        (_emit_round). Kept so verify_script_budget can still size Config D."""
        t_signed = self.t1_signed if round_idx == 0 else self.t2_signed
        t_bonus = self.t1_bonus if round_idx == 0 else self.t2_bonus
        t_total = t_signed + t_bonus
        
        script = b''
        
        # Push n HORS commitments (reversed order)
        for i in range(self.n - 1, -1, -1):
            script += push_data(self.hors_commitments[round_idx][i])
        
        # Push n dummy sigs (reversed order)
        for i in range(self.n - 1, -1, -1):
            script += push_data(self.dummy_sigs[round_idx][i])
        
        # OP_0 (CHECKMULTISIG dummy)
        script += bytes([OP_0])
        
        # sig_nonce (hardcoded, SIGHASH_ALL)
        script += push_data(sig_nonce_bytes)
        
        # Signed selections (9 ops each)
        for i in range(t_signed):
            idx_pos = 2 * self.n + 1 - i
            sanitize = self.n - i
            preimage_pos = 2 * self.n + 1 + t_total - 2 * i
            
            script += push_number(idx_pos)
            script += bytes([OP_ROLL])
            script += push_number(sanitize)
            script += bytes([OP_MIN])
            script += bytes([OP_DUP])
            script += push_number(self.n + 1)
            script += bytes([OP_ADD])
            script += bytes([OP_ROLL])
            script += push_number(preimage_pos)
            script += bytes([OP_ROLL])
            script += bytes([OP_HASH160])
            script += bytes([OP_EQUALVERIFY])
            script += bytes([OP_ROLL])
        
        # Bonus selections (3 ops each)
        for i in range(t_bonus):
            j = t_signed + i
            idx_pos = 2 * self.n + 1 - j
            sanitize = self.n - j
            
            script += push_number(idx_pos)
            script += bytes([OP_ROLL])
            script += push_number(sanitize)
            script += bytes([OP_MIN])
            script += bytes([OP_ROLL])
        
        # Puzzle: ROLL key_nonce + DUP + SHA256 + CHECKSIGVERIFY
        puzzle_pos = 2 * self.n + 2  # adjusted
        
        if self.hash_mode == 'sha256_double':
            # Double hash mode: hash_choice is in witness adjacent to key_nonce
            # After selection loop, hash_choice is at puzzle_pos, key_nonce at puzzle_pos+1
            # ROLL hash_choice first, then key_nonce
            script += push_number(puzzle_pos + 1)
            script += bytes([OP_ROLL])             # get hash_choice
            script += push_number(puzzle_pos + 1)
            script += bytes([OP_ROLL])             # get key_nonce
            script += bytes([OP_DUP])              # copy key_nonce for CHECKMULTISIG
            # Stack: ... hash_choice key_nonce key_nonce_copy
            # OP_ROT brings hash_choice to top
            OP_ROT = 0x7b
            script += bytes([OP_ROT])              # [kn, kn_copy, hash_choice]
            script += bytes([OP_IF])
            script += bytes([OP_SHA256_OP])         # pre-hash if bit=1
            script += bytes([OP_ENDIF])
            script += bytes([OP_SHA256_OP])         # always hash
            # Adjust key_puzzle position (+1 for hash_choice witness element)
            puzzle_key_pos = puzzle_pos + 1
        else:
            # Single hash mode (sha256 or ripemd160)
            script += push_number(puzzle_pos)
            script += bytes([OP_ROLL])
            script += bytes([OP_DUP])
            if self.hash_mode == 'ripemd160':
                script += bytes([OP_RIPEMD160_OP])
            else:
                script += bytes([OP_SHA256_OP])
            puzzle_key_pos = puzzle_pos
        
        # CHECKSIGVERIFY for sig_puzzle
        script += push_number(puzzle_key_pos)
        script += bytes([OP_ROLL])
        script += bytes([OP_CHECKSIGVERIFY])
        
        # CHECKMULTISIG (t+1)-of-(t+1)
        m = t_total + 1
        script += push_number(m)
        script += bytes([OP_2])
        script += bytes([OP_ROLL])
        
        # Roll t dummy pubkeys
        cms_roll_pos = 2 * self.n + 3 + (1 if self.hash_mode == 'sha256_double' else 0)
        for j in range(t_total):
            script += push_number(cms_roll_pos)
            script += bytes([OP_ROLL])
        
        script += push_number(m)  # N = t+1
        script += bytes([OP_CHECKMULTISIG])
        
        return script
    
    def build_full_script_sections(self, pin_sig, round1_sig, round2_sig):
        """Build the complete locking script as (pin_sub, r1_sub, r2_sub).
        Single-hash modes thread a shared stack model so round 2's OP_ROLL
        positions account for what round 1 leaves on the stack (the cross-round
        drift the legacy path missed)."""
        if self.hash_mode in ('ripemd160', 'sha256'):
            m = _StackModel()
            # full witness (bottom..top): round-2 block, round-1 block, pin kp, kn
            self._seed_witness(m, 1)
            self._seed_witness(m, 0)
            m.push(('pin_kp',)); m.push(('pin_kn',))
            pin_sub = self.build_pinning_script(pin_sig)
            self._model_pinning(m)
            r1_sub, _ = self._emit_round(m, 0, round1_sig, self._canonical_subset(0),
                                         terminal=False)
            r2_sub, _ = self._emit_round(m, 1, round2_sig, self._canonical_subset(1),
                                         terminal=True)
            return pin_sub, r1_sub, r2_sub
        # sha256_double: legacy concatenation (not consensus-corrected)
        pin_sub = self.build_pinning_script(pin_sig)
        r1_sub = self.build_round_script(0, round1_sig)
        r2_sub = self.build_round_script(1, round2_sig)
        return pin_sub, r1_sub, r2_sub

    def build_full_script(self, pin_sig, round1_sig, round2_sig):
        """Build the complete locking script. Single-hash modes thread a shared
        stack model so round 2's OP_ROLL positions account for what round 1 leaves
        on the stack (the cross-round drift the legacy path missed)."""
        pin_sub, r1_sub, r2_sub = self.build_full_script_sections(pin_sig, round1_sig, round2_sig)
        return pin_sub + r1_sub + r2_sub
    
    @staticmethod
    def count_opcodes(script):
        """Count non-push opcodes matching Bitcoin Core's MAX_OPS_PER_SCRIPT rule.

        Bitcoin Core: `if (opcode > OP_16 && ++nOpCount > MAX_OPS_PER_SCRIPT)`.
        OP_16 == 0x60, so opcodes STRICTLY GREATER than 0x60 count.
        OP_0 (0x00), OP_1..OP_16 (0x51..0x60) and data pushes (0x01..0x4e) do NOT count.

        IMPORTANT: This is the STATIC count only. OP_CHECKMULTISIG and
        OP_CHECKMULTISIGVERIFY add their `nKeysCount` (the N value) to
        nOpCount at runtime. Use count_opcodes_runtime() for the full check.

        Returns static_count (int).
        """
        i = 0
        count = 0
        while i < len(script):
            op = script[i]
            if op == 0:  # OP_0 (push empty)
                i += 1
            elif 1 <= op <= 75:  # direct push of 1-75 bytes
                i += 1 + op
            elif op == 0x4c:  # OP_PUSHDATA1
                if i + 1 < len(script):
                    sz = script[i + 1]
                    i += 2 + sz
                else:
                    i += 1
            elif op == 0x4d:  # OP_PUSHDATA2
                if i + 2 < len(script):
                    sz = script[i + 1] | (script[i + 2] << 8)
                    i += 3 + sz
                else:
                    i += 1
            elif op == 0x4e:  # OP_PUSHDATA4
                if i + 4 < len(script):
                    sz = (script[i + 1] | (script[i + 2] << 8)
                          | (script[i + 3] << 16) | (script[i + 4] << 24))
                    i += 5 + sz
                else:
                    i += 1
            else:
                # Bitcoin Core: `if (opcode > OP_16 && ...)`
                # OP_16 = 0x60. So op > 0x60 counts.
                if op > 0x60:
                    count += 1
                i += 1
        return count

    @staticmethod
    def count_opcodes_runtime(script):
        """Count opcodes INCLUDING the dynamic CHECKMULTISIG addition.

        Bitcoin Core's OP_CHECKMULTISIG does:
            nOpCount += nKeysCount;   // N value popped from stack
            if (nOpCount > MAX_OPS_PER_SCRIPT) return OP_COUNT_ERROR;

        nKeysCount is the value that was pushed RIGHT BEFORE CHECKMULTISIG.
        We detect it by looking at the preceding push instruction statically.
        This assumes the N value is a literal number push (as it is in our
        scripts) rather than computed at runtime.

        Returns (total_runtime_count, n_values_for_multisigs).
        """
        i = 0
        count = 0
        multisig_ns = []
        last_pushed_n = None  # tracks the most recent number pushed (for CHECKMULTISIG)

        while i < len(script):
            op = script[i]

            # Determine what was pushed (so we can detect the N before CHECKMULTISIG)
            if op == 0:  # OP_0 pushes empty/0
                last_pushed_n = 0
                i += 1
                continue
            if 1 <= op <= 75:
                # Direct push of `op` bytes; treat as number if it's 1 byte
                if op == 1 and i + 1 < len(script):
                    last_pushed_n = script[i + 1]
                else:
                    last_pushed_n = None  # not a small number
                i += 1 + op
                continue
            if op == 0x4c:
                sz = script[i + 1] if i + 1 < len(script) else 0
                last_pushed_n = None
                i += 2 + sz
                continue
            if op == 0x4d:
                sz = (script[i + 1] | (script[i + 2] << 8)) if i + 2 < len(script) else 0
                last_pushed_n = None
                i += 3 + sz
                continue
            if op == 0x4e:
                sz = 0
                if i + 4 < len(script):
                    sz = (script[i + 1] | (script[i + 2] << 8)
                          | (script[i + 3] << 16) | (script[i + 4] << 24))
                last_pushed_n = None
                i += 5 + sz
                continue

            # OP_1..OP_16 push 1..16 but don't count toward nOpCount
            if 0x51 <= op <= 0x60:
                last_pushed_n = op - 0x50
                i += 1
                continue

            # Real opcode (op > OP_16)
            count += 1

            # OP_CHECKMULTISIG / OP_CHECKMULTISIGVERIFY add N keys to nOpCount
            if op == 0xae or op == 0xaf:
                if last_pushed_n is None:
                    raise ValueError(
                        "CHECKMULTISIG without a literal N push right before it - "
                        "cannot statically compute runtime op count")
                count += last_pushed_n
                multisig_ns.append(last_pushed_n)

            last_pushed_n = None
            i += 1

        return count, multisig_ns
    
    def get_round_script_code(self, round_idx, sig_nonce_bytes, selected_dummy_sigs):
        """
        Get the scriptCode for a round after FindAndDelete removes
        the selected dummy signatures.
        """
        script = self.build_round_script(round_idx, sig_nonce_bytes)
        # FindAndDelete removes each selected dummy sig
        for sig in selected_dummy_sigs:
            script = find_and_delete(script, sig)
        return script


# ============================================================
# Quick test
# ============================================================

if __name__ == "__main__":
    print("=== Transaction test ===")
    
    # Create a simple transaction
    tx = Transaction(version=1, locktime=0)
    tx.add_input(TxIn(b'\x00' * 32, 0, b'', 0xffffffff))
    tx.add_output(TxOut(50000, b'\x76\xa9' + b'\x14' + b'\x00' * 20 + b'\x88\xac'))
    
    serialized = tx.serialize()
    print(f"Tx serialized: {len(serialized)} bytes")
    
    # Test sighash
    z = tx.sighash(0, b'\x00' * 25, sighash_type=0x01)
    print(f"Sighash: {z:#066x}")
    
    # Test script builder
    print("\n=== Script builder test (small n=5, t=2) ===")
    builder = QSBScriptBuilder(n=5, t1_signed=2, t2_signed=2)
    builder.generate_keys()
    
    # Create dummy sig_nonce
    pin_sig = encode_der_sig(123456789, 987654321, sighash=0x01)
    r1_sig = encode_der_sig(111111111, 222222222, sighash=0x01)
    r2_sig = encode_der_sig(333333333, 444444444, sighash=0x01)
    
    full_script = builder.build_full_script(pin_sig, r1_sig, r2_sig)
    print(f"Full script: {len(full_script)} bytes")
    
    # Test FindAndDelete
    print("\n=== FindAndDelete test ===")
    test_script = push_data(b'\xaa\xbb') + push_data(b'\xcc\xdd') + push_data(b'\xaa\xbb')
    deleted = find_and_delete(test_script, b'\xaa\xbb')
    assert deleted == push_data(b'\xcc\xdd'), "FindAndDelete failed"
    print("[OK] FindAndDelete")
    
    print("\n[ALL OK]")
