"""The expert cache's exactness rests on how MLX picks its expert matmul kernel (offload._starts). These tests check
that rule on the installed MLX, so an upgrade that moves it fails here instead of drifting the cache's output.

Run: local_mlx/.venv/bin/python -m unittest local_mlx/tests/kernels/test_expert_kernels.py (needs Metal)."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx_lm.models import switch_layers as SL  # noqa: E402

from bistro_local import offload as O  # noqa: E402

K, N, GS, BITS = 1024, 256, 64, 4


def _bank(E, quantized, seed):
    mx.random.seed(seed)
    w = (mx.random.normal((E, N, K)) * 0.02).astype(mx.float16)
    return mx.quantize(w, group_size=GS, bits=BITS) if quantized else (w,)


def _call(x, bank, ids, srt):
    idx = mx.array(np.asarray(ids, np.uint32))
    if len(bank) == 3:
        y = mx.gather_qmm(x, *bank, rhs_indices=idx, transpose=True, group_size=GS, bits=BITS, sorted_indices=srt)
    else:
        y = mx.gather_mm(x, mx.swapaxes(bank[0], -1, -2), rhs_indices=idx, sorted_indices=srt)
    mx.eval(y)
    return np.array(y.astype(mx.float32)).reshape(len(ids), -1)


def _switch(E, quantized):
    m = SL.SwitchGLU(K, N, E)
    if quantized:
        nn.quantize(m, group_size=GS, bits=BITS)
    return m


class ExpertKernels(unittest.TestCase):
    def test_sorted_calls_batch_where_starts_says(self):
        """Below its start a sorted call equals per-pair calls; at its start it takes the batched kernel."""
        for quantized in (True, False):
            for E in (8, 16, 64):
                start = int(O._starts(_switch(E, quantized), E)[0])
                bank = _bank(E, quantized, E)
                for B, batched in ((start - 1, False), (start, True)):
                    ids = np.sort(np.random.default_rng(B + E).integers(0, E, B))
                    x = (mx.random.normal((B, 1, K)) * 0.5).astype(mx.float16)
                    alone = np.concatenate([_call(x[i:i + 1], bank, ids[i:i + 1], False) for i in range(B)])
                    srt = B >= O._sort_min()   # as mlx-lm's switch layers decide
                    same = float(np.abs(_call(x, bank, ids, srt) - alone).max()) == 0.0
                    with self.subTest(quantized=quantized, E=E, B=B):
                        self.assertEqual(same, not batched, "MLX's expert-kernel rule changed; update offload._starts")

    def test_batched_rows_do_not_depend_on_bank_or_padding(self):
        """A batched call on a sub-bank, padded with copies, gives the full bank's rows bit for bit."""
        for quantized in (True, False):
            E = 64
            bank = _bank(E, quantized, 3)
            B = int(O._starts(_switch(E, quantized), E)[0]) * 2
            ids = np.sort(np.random.default_rng(5).integers(0, E, B))
            x = (mx.random.normal((B, 1, K)) * 0.5).astype(mx.float16)
            full = _call(x, bank, ids, True)
            for g0 in (0, 24):
                grp = np.arange(g0, g0 + 8)
                sel = np.nonzero(np.isin(ids, grp))[0]
                sub = tuple(a[mx.array(grp)] for a in bank)
                pad = max(len(sel), int(O._starts(_switch(8, quantized), 8)[0]))
                rows = np.concatenate([sel, np.full(pad - len(sel), sel[0])])
                local = ids[rows] - g0
                order = np.argsort(local, kind="stable")
                inv = np.empty(pad, int)
                inv[order] = np.arange(pad)
                got = _call(x[mx.array(rows[order])], sub, local[order], True)[inv[:len(sel)]]
                with self.subTest(quantized=quantized, group=g0):
                    self.assertEqual(float(np.abs(got - full[sel]).max()), 0.0)

    def test_exact_call_matches_the_resident_switch(self):
        """offload.exact_call / whole_call on an 8- and a 96-row bank reproduce the resident SwitchGLU bit for bit, for
        whole calls and for groups, on both sides of the resident call's batching start."""
        for quantized in (True, False):
            E = 64
            ref = _switch(E, quantized)
            mx.eval(ref.parameters())
            for T in (16, 40, 160, 320):     # pairs = 8 x tokens: around 64 and 4E = 256
                tok = T // 8
                mx.random.seed(T)
                x = (mx.random.normal((1, tok, K)) * 0.5).astype(mx.float16)
                ids = np.stack([np.random.default_rng(T + i).choice(E, 8, replace=False) for i in range(tok)])[None]
                want = np.array(ref(x, mx.array(ids.astype(np.uint32))).astype(mx.float32))
                flat = ids.reshape(-1)
                for slots in (8, 96):
                    used = np.unique(flat)
                    groups = [used[i:i + slots] for i in range(0, len(used), slots)] if slots < E else [used]
                    got = np.zeros((flat.size, K), np.float32)   # SwitchGLU maps back to its input size
                    for grp in groups:
                        sw = _switch(slots, quantized)
                        params = dict(nn.utils.tree_flatten(ref.parameters()))
                        lookup = np.full(E, 0, np.int64)
                        lookup[grp] = np.arange(len(grp))
                        rows_of = np.zeros(slots, np.int64)
                        rows_of[:len(grp)] = grp
                        sw.update(nn.utils.tree_unflatten([(k, v[mx.array(rows_of)]) for k, v in params.items()]))
                        call = lambda a, b, sw=sw: SL.SwitchGLU.__call__(sw, a, b)   # noqa: E731
                        if len(groups) == 1:
                            y = O.whole_call(sw, call, x, lookup[ids], E)
                            got = np.array(y.astype(mx.float32)).reshape(flat.size, K)
                            break
                        sel = np.nonzero(np.isin(flat, grp))[0]
                        ys = O.exact_call(sw, call, x.reshape(-1, K), sel // 8, lookup[flat[sel]], flat.size, E)
                        got[sel] = np.array(ys.astype(mx.float32))
                    with self.subTest(quantized=quantized, pairs=T, slots=slots):
                        self.assertEqual(float(np.abs(got - want.reshape(flat.size, K)).max()), 0.0)


if __name__ == "__main__":
    unittest.main()
