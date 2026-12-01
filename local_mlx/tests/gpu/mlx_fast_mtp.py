"""Receipts for `mlx_fast` MTP drafting and the device draft chain.

Run on a Metal host:

    local_mlx/.venv/bin/python local_mlx/tests/gpu/mlx_fast_mtp.py --json OUT.json

There is no MTP checkpoint in this Mac's cache, so the test builds one: a tiny
Qwen3.5-shaped trunk (4 layers, pure full attention, hidden 256, 8/2 heads,
head_dim 64, vocab 512) plus a `mtp.*` NextN head, saved to a scratch folder in
the checkpoint's own names and loaded back through `mlx_fast.mtp.attach`. The
same checkpoint is also quantized to affine 4-bit g64 so the verify matmul
fork is exercised inside the round.

Checks (AGENTS.md §16.4 exactness, §16.14 alignment):
  * the trunk tap returns bit-identical logits to the stock model call;
  * greedy MTP tokens are identical to plain decoding for 256 tokens;
  * sampled episodes' first-token distribution matches plain decoding (TV);
  * the device chain's host confirmation agrees with the serial pick;
  * the gate switches MTP off when drafts do not accept, and output is unchanged.

Timing is reported, not asserted: a random head accepts ~0 drafts, so the
number is a cost bound, and the gate's job is to make that cost vanish.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
import os
import statistics
import tempfile
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from bistro_local.mlx_fast import device_chain as DC
from bistro_local.mlx_fast import mtp, spec

TRUNK = {
    "model_type": "qwen3_5", "hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 4,
    "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64, "rms_norm_eps": 1e-6,
    "vocab_size": 512, "max_position_embeddings": 512, "full_attention_interval": 1,
    "linear_num_value_heads": 4, "linear_num_key_heads": 2, "linear_key_head_dim": 32,
    "linear_value_head_dim": 32, "linear_conv_kernel_dim": 4, "tie_word_embeddings": False,
    "rope_parameters": {"type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
    "mtp_num_hidden_layers": 1,
}


def _model(config, quant: dict | None = None, weights: dict | None = None, seed: int = 7):
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

    mx.random.seed(seed)
    m = TextModel(TextModelArgs.from_dict(config))
    m.model.ssm_idx = None      # pure-attention variant: every layer is full attention
    m.model.fa_idx = 0
    m.set_dtype(mx.bfloat16)
    m.eval()
    if quant is not None:
        nn.quantize(m, group_size=int(quant["group_size"]), bits=int(quant["bits"]), mode=quant.get("mode", "affine"))
    if weights is None:
        mx.eval(m.parameters())
    else:
        m.load_weights(list(weights.items()))
        m.set_dtype(mx.bfloat16)   # quantized scales arrive in the checkpoint dtype
    return m


def build_checkpoint(folder: str, quant: dict | None = None, seed: int = 7, config: dict | None = None) -> dict:
    """Save a trunk + a random `mtp.*` head to `folder`; return the model."""
    config = dict(config or TRUNK)
    model = _model(config, quant=quant, seed=seed)
    head = mtp.build_head(model).head
    head_weights = {"mtp." + k: (mx.random.normal(v.shape) * 0.02).astype(v.dtype)
                    for k, v in tree_flatten(head.parameters())}
    trunk_weights = dict(tree_flatten(model.parameters()))
    if quant is not None:  # a real MLX checkpoint stores scales/biases in the weight dtype
        trunk_weights = {k: (v.astype(mx.bfloat16) if k.endswith((".scales", ".biases")) else v)
                         for k, v in trunk_weights.items()}
        head_weights = {k: (v.astype(mx.bfloat16) if k.endswith((".scales", ".biases")) else v)
                        for k, v in head_weights.items()}
    mx.save_safetensors(os.path.join(folder, "model.safetensors"), {**trunk_weights, **head_weights})
    if quant is not None:
        config["quantization"] = {"group_size": quant["group_size"], "bits": quant["bits"], "mode": "affine"}
    with open(os.path.join(folder, "config.json"), "w") as fh:
        json.dump(config, fh)
    return model, config, trunk_weights


HYBRID = dict(TRUNK, full_attention_interval=2)
#: A quantized trunk big enough for the verify-matmul gate (K >= 1024, N >= 4096
#: at the lm_head). Still small enough to load in a second.
MEDIUM = dict(TRUNK, hidden_size=1024, intermediate_size=2048, num_attention_heads=8,
              num_key_value_heads=2, head_dim=128, vocab_size=8192)


def build_hybrid_checkpoint(folder: str, seed: int = 21) -> dict:
    """A real GDN-hybrid Qwen3.5 export (2 linear + 2 full-attention layers)."""
    from mlx_lm.models.qwen3_5 import TextModel, TextModelArgs

    mx.random.seed(seed)
    model = TextModel(TextModelArgs.from_dict(HYBRID))
    model.set_dtype(mx.bfloat16)
    model.eval()
    mx.eval(model.parameters())
    head = mtp.build_head(model).head
    weights = dict(tree_flatten(model.parameters()))
    weights.update({"mtp." + k: (mx.random.normal(v.shape) * 0.02).astype(v.dtype)
                    for k, v in tree_flatten(head.parameters())})
    mx.save_safetensors(os.path.join(folder, "model.safetensors"), weights)
    config = dict(HYBRID)
    config.update(model_type="qwen3_5_mtp", num_nextn_predict_layers=1,
                  text_config={k: v for k, v in HYBRID.items() if k != "mtp_num_hidden_layers"})
    with open(os.path.join(folder, "config.json"), "w") as fh:
        json.dump(config, fh)
    return config


def plain_greedy(model, prompt, n):
    cache = model.make_cache()
    y = prompt[-1]
    for i in range(0, len(prompt) - 1, 8):
        model(mx.array([prompt[i:min(i + 8, len(prompt) - 1)]]), cache=cache)
    out = []
    for _ in range(n):
        logits = model(mx.array([[y]]), cache=cache)
        row = logits[0, -1]
        # Same arithmetic as `generate_step` + its greedy sampler: the row
        # logsumexp is subtracted in the model dtype before the argmax.
        y = int(mx.argmax(row - mx.logsumexp(row)).item())
        out.append(y)
    return out


def plain_first_token(model, prompt, sampler):
    cache = model.make_cache()
    for i in range(0, len(prompt) - 1, 8):
        model(mx.array([prompt[i:min(i + 8, len(prompt) - 1)]]), cache=cache)
    row = model(mx.array([[prompt[-1]]]), cache=cache)[0, -1]
    logp = row - mx.logsumexp(row)
    return int(sampler(logp).item())


def mtp_first_token(model, prompt, sampler):
    drafter = mtp.head_of(model)
    cache = model.make_cache()
    hidden = spec.prefill(model, cache, prompt, step=8)
    mtp_cache = drafter.cache(len(prompt) - 1)
    it = spec.generate(model, drafter, cache, prompt[-1], hidden, mtp_cache, k=4, greedy=False, sampler=sampler,
                       max_new=1, temperature=0.05, top_p=1.0, top_k=0, hist=prompt)
    return int(next(iter(it))[0])


def app_sampler(temp: float, top_p: float = 1.0):
    """The sampler the app builds (serve.py, mlx_chat.py): mlx-lm's, carrying its exact probability law, which
    `spec.generate` uses for rejection sampling."""
    from mlx_lm.sample_utils import make_sampler

    from bistro_local.dory_selfspec import make_mlx_probs_fn

    s = make_sampler(temp=temp, top_p=top_p)
    s._bistro_probs_fn = make_mlx_probs_fn(temp=temp, top_p=top_p if top_p < 1 else 0.0)
    return s


def plain_sampled(model, prompt, sampler, n):
    cache = model.make_cache()
    for i in range(0, len(prompt) - 1, 8):
        model(mx.array([prompt[i:min(i + 8, len(prompt) - 1)]]), cache=cache)
    y, out = prompt[-1], []
    for _ in range(n):
        row = model(mx.array([[y]]), cache=cache)[0, -1]
        y = int(sampler(row - mx.logsumexp(row)).item())
        out.append(y)
    return tuple(out)


def mtp_sampled(model, prompt, sampler, n, temp, top_p, stats):
    drafter = mtp.head_of(model)
    cache = model.make_cache()
    hidden = spec.prefill(model, cache, prompt, step=8)
    st: dict = {}
    out = tuple(t for t, _ in spec.generate(model, drafter, cache, prompt[-1], hidden, drafter.cache(len(prompt) - 1),
                                            k=4, greedy=False, sampler=sampler, max_new=n, temperature=temp,
                                            top_p=top_p, top_k=0, hist=prompt, stats=st))
    for key in ("drafted", "accepted"):
        stats[key] = stats.get(key, 0) + int(st.get(key, 0))
    stats["accept_rule"] = st.get("accept_rule")
    return out


def rejection_law(model, prompt, temp, top_p, n):
    from bistro_local.dory_selfspec import make_mlx_probs_fn

    drafter = mtp.head_of(model)
    cache = model.make_cache()
    hidden = spec.prefill(model, cache, prompt, step=8)
    row = model(mx.array([[prompt[-1]]]), cache=cache)[0, -1]
    p = make_mlx_probs_fn(temp=temp, top_p=top_p if top_p < 1 else 0.0)(row - mx.logsumexp(row)).reshape(-1)
    logits, _ = drafter.step(hidden, mx.array([[prompt[-1]]]), drafter.cache(len(prompt) - 1))
    ids, probs = DC.support(logits, temperature=temp)
    q = spec._q_vector(ids, probs, top_p, int(p.shape[0]))
    mx.eval(p, q)
    logq = mx.where(q > 0, mx.log(mx.maximum(q, 1e-38)), -mx.inf)
    got, direct, kept = Counter(), Counter(), 0
    for _ in range(n):
        d = int(mx.random.categorical(logq).item())
        tok, ok = spec.rejection_step(p, q, d)
        got[tok] += 1
        kept += int(ok)
        direct[spec._draw(p)] += 1
    pn = {i: float(v) for i, v in enumerate(p.tolist()) if v > 0}
    return {"tv_rejection": tv(got, pn), "tv_floor": tv(direct, pn), "accept": kept / n,
            "accept_expected": float(mx.minimum(p, q).sum().item()),
            "accept_match_rule": float((p * q).sum().item())}


def mtp_tokens(model, prompt, k, n, greedy=True, sampler=None, gate=True):
    drafter = mtp.head_of(model)
    cache = model.make_cache()
    hidden = spec.prefill(model, cache, prompt, step=8)
    mtp_cache = drafter.cache(len(prompt) - 1)
    stats: dict = {}
    out = [t for t, _ in spec.generate(model, drafter, cache, prompt[-1], hidden, mtp_cache, k=k, greedy=greedy,
                                       sampler=sampler, max_new=n, temperature=0.8 if sampler else 1.0,
                                       top_p=0.9 if sampler else 1.0, top_k=0, hist=prompt,
                                       stats=stats, gate=spec.MTPGate(k) if gate else spec.MTPGate(0))]
    return out, stats


def alignment_check(model, prompt, reference, positions=32, window=8):
    """Teacher-forced row alignment of a batched (verify-shaped) pass.

    `reference` is the plain-decoded continuation. Every row's distribution from
    a `window`-row pass over the reference tokens is compared with the same
    row's single-token distribution; that is the shape a verify pass computes.
    """
    import numpy as np

    seq = list(prompt) + list(reference[:positions])
    ref_rows = []
    cache = model.make_cache()
    for i in range(0, len(prompt) - 1, 8):
        model(mx.array([prompt[i:min(i + 8, len(prompt) - 1)]]), cache=cache)
    y = prompt[-1]
    for i in range(positions):
        logits = model(mx.array([[y]]), cache=cache)[0, -1].astype(mx.float32)
        mx.eval(logits)
        ref_rows.append(np.array(logits))
        y = reference[i]
    cand_rows = []
    cache = model.make_cache()
    for i in range(0, len(prompt) - 1, 8):
        model(mx.array([prompt[i:min(i + 8, len(prompt) - 1)]]), cache=cache)
    start = len(prompt) - 1
    for i in range(0, positions, window):
        chunk = seq[start + i:start + i + window]
        logits = model(mx.array([chunk]), cache=cache)[0].astype(mx.float32)
        mx.eval(logits)
        for row in range(logits.shape[0]):
            cand_rows.append(np.array(logits[row]))
    kls, top1 = [], []
    for a, b in zip(ref_rows, cand_rows):
        pa = np.exp(a - a.max()); pa /= pa.sum()
        pb = np.exp(b - b.max()); pb /= pb.sum()
        kls.append(float(np.sum(pa * (np.log(pa + 1e-12) - np.log(pb + 1e-12)))))
        top1.append(float(int(a.argmax()) == int(b.argmax())))
    return {"kl_mean": float(np.mean(kls)), "kl_row": float(np.max(kls)), "top1": float(np.mean(top1)),
            "rows": positions}


def tv(a: dict, b: dict) -> float:
    keys = set(a) | set(b)
    na, nb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a.get(k, 0) / na - b.get(k, 0) / nb) for k in keys)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--episodes", type=int, default=240)
    args = ap.parse_args()
    if not mx.metal.is_available():
        print("no Metal device")
        return 2
    from p1_matrix import lock   # the shared GPU lock (Round B rule)

    lease = lock()
    try:
        return _run(args)
    finally:
        lease.rmdir()


def _run(args) -> int:
    from mlx_lm.sample_utils import make_sampler

    receipt: dict = {"device": str(mx.default_device()), "mlx": mx.__version__}
    tmp = tempfile.mkdtemp(prefix="bistro-mtp-")
    model, config, _ = build_checkpoint(tmp)
    receipt["attach"] = mtp.attach(model, tmp, config)
    receipt["declares"] = mtp.declares(config)
    receipt["supports"] = mtp.supports(model)

    # 1. trunk tap is bit-identical to the stock call
    ids = mx.array([list(range(20, 45))])
    stock = model(ids, cache=model.make_cache())
    logits, hidden = mtp.trunk(model, ids, model.make_cache())
    mx.eval(stock, logits, hidden)
    receipt["trunk_exact"] = bool((stock == logits).all())
    receipt["hidden_shape"] = list(hidden.shape)

    # 2. greedy identity, 256 tokens, k=4
    prompt = list(range(20, 60))
    t0 = time.perf_counter()
    plain = plain_greedy(model, prompt, 256)
    receipt["plain_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    got, st = mtp_tokens(model, prompt, 4, 256)
    receipt["mtp_s"] = time.perf_counter() - t0
    receipt["greedy_identical"] = plain == got
    receipt["greedy_stats"] = st

    # 3. device chain: host confirmation agrees with the lazy pick
    agree = 0
    for i in range(200):
        mx.random.seed(1000 + i)
        row = mx.random.normal((1, 512)).astype(mx.float16)
        ids_s, probs = DC.support(row, temperature=0.8, top_k=40)
        u = DC.uniforms(1)
        pick = DC.pick_lazy(ids_s, probs, u, top_p=0.9)
        mx.eval(pick, ids_s, probs, u)
        agree += int(DC.confirm(ids_s, probs, float(u.item()), top_p=0.9) == int(pick.item()))
    receipt["chain_agreement"] = agree / 200

    # 4. sampled first-token distribution, plain vs MTP
    # temperature applies to log-probabilities in mlx-lm's sampler, so a low
    # temperature peaks the law and makes 200 episodes a sharp TV test
    sampler = make_sampler(temp=0.05, top_p=1.0)
    mx.random.seed(11)
    ca: dict = {}
    for _ in range(args.episodes):
        tok = plain_first_token(model, prompt, sampler)
        ca[tok] = ca.get(tok, 0) + 1
    mx.random.seed(11)
    cb: dict = {}
    for _ in range(args.episodes):
        tok = mtp_first_token(model, prompt, sampler)
        cb[tok] = cb.get(tok, 0) + 1
    receipt["sampled_tv"] = tv(ca, cb)
    receipt["sampled_plain_top"] = sorted(ca.items(), key=lambda kv: -kv[1])[:5]
    receipt["sampled_mtp_top"] = sorted(cb.items(), key=lambda kv: -kv[1])[:5]

    # 4b. exact rejection sampling on Metal, with the real trunk's p and the real head's q at the first depth.
    # Drafts d ~ q are kept with probability min(1, p/q), rejections draw from the residual; the empirical law
    # must match p as closely as direct sampling from p does (the noise floor), and acceptance must match its
    # expectation sum(min(p, q)), against sum(p*q) for the old accept-when-the-target's-sample-equals-d rule.
    rs: dict = {}
    for temp, top_p in ((0.7, 0.9), (1.0, 1.0)):
        rs[f"t{temp}_p{top_p}"] = rejection_law(model, prompt, temp, top_p, 4000)
    receipt["rejection"] = rs
    # 4c. end to end through spec.generate with the app's sampler: the accept rule in force
    st4: dict = {}
    s = app_sampler(0.7, 0.9)
    for _ in range(8):
        mtp_sampled(model, prompt, s, 16, 0.7, 0.9, st4)
    receipt["rejection_generate"] = st4

    # 5. quantized 4-bit checkpoint: qmm fork inside the round, still lossless
    qdir = tempfile.mkdtemp(prefix="bistro-mtp-q-")
    qmodel, qconfig, qweights = build_checkpoint(qdir, quant={"bits": 4, "group_size": 64}, seed=13,
                                                 config=MEDIUM)
    qconfig["quantization"] = {"group_size": 64, "bits": 4, "mode": "affine"}
    with open(os.path.join(qdir, "config.json"), "w") as fh:
        json.dump(qconfig, fh)
    loaded = _model(qconfig, quant={"bits": 4, "group_size": 64}, weights=None, seed=13)
    trunk_only = {k: v for k, v in qweights.items() if not k.startswith("mtp.")}
    loaded.load_weights(list(trunk_only.items()))
    receipt["quant_attach"] = mtp.attach(loaded, qdir, qconfig)
    from bistro_local import mlx_fast

    os.environ["BISTRO_MLX_FAST"] = "qmm"     # the fork is opt-in; measure it engaged
    mlx_fast.install(loaded, qconfig, qdir)
    mlx_fast.reset_stats()
    qplain = plain_greedy(loaded, prompt, 32)
    qalign = alignment_check(loaded, prompt, qplain, positions=24)
    qgot, qst = mtp_tokens(loaded, prompt, 4, 32)
    receipt["quant_alignment"] = qalign
    receipt["quant_greedy_diffs"] = sum(1 for a, b in zip(qplain, qgot) if a != b)
    receipt["quant_qmm_engaged"] = mlx_fast.status()["counts"]["qmm"].get("engage", 0)
    receipt["quant_stats"] = qst
    # the same drift with the fork off isolates the trunk's batched numerics
    os.environ["BISTRO_MLX_FAST"] = "off"
    try:
        nplain = plain_greedy(loaded, prompt, 32)
        ngot, _ = mtp_tokens(loaded, prompt, 4, 32)
        receipt["quant_greedy_diffs_stock_qmm"] = sum(1 for a, b in zip(nplain, ngot) if a != b)
        receipt["quant_align_stock_qmm"] = alignment_check(loaded, prompt, nplain)
    finally:
        os.environ.pop("BISTRO_MLX_FAST", None)

    # 6. the app's own load route: model_type qwen3_5_mtp -> trunk alias -> attach
    hdir = tempfile.mkdtemp(prefix="bistro-mtp-h-")
    hconfig = build_hybrid_checkpoint(hdir)
    from bistro_local import mlx_engine

    seen = mlx_engine.check_mlx_support(hdir, None)
    from pathlib import Path
    from mlx_lm.utils import load_model

    hybrid_model, hloaded = load_model(Path(hdir), lazy=True, trust_remote_code=True)
    mx.eval(hybrid_model.parameters())
    hinstall = mlx_fast.install(hybrid_model, hloaded, hdir)
    receipt["app_route"] = {"model_type": seen.get("model_type"), "class": type(hybrid_model).__name__,
                            "install": hinstall, "can_speculate": mtp.can_speculate(hybrid_model)}
    hout = hybrid_model(mx.array([[5, 6, 7, 8]]), cache=hybrid_model.make_cache())
    mx.eval(hout)
    receipt["hybrid_forward"] = list(hout.shape)

    # 7. gate off leaves output identical and close to plain cost
    gated, gst = mtp_tokens(model, prompt, 4, 128, gate=True)
    plain128 = plain_greedy(model, prompt, 128)
    receipt["gate_identical"] = gated == plain128
    receipt["gate_off"] = gst.get("gate_off")

    print(f"attach {receipt['attach']}  trunk_exact={receipt['trunk_exact']}")
    print(f"greedy identical (256 tok): {receipt['greedy_identical']}  plain {receipt['plain_s']:.2f}s "
          f"mtp {receipt['mtp_s']:.2f}s")
    print(f"greedy stats: { {k: (round(v, 3) if isinstance(v, float) else v) for k, v in st.items()} }")
    print(f"chain host agreement: {receipt['chain_agreement']:.3f}")
    print(f"sampled TV (plain vs mtp, {args.episodes} episodes): {receipt['sampled_tv']:.3f}")
    for name, r in receipt["rejection"].items():
        print(f"rejection {name}: TV vs p {r['tv_rejection']:.3f} (direct sampling {r['tv_floor']:.3f}); "
              f"accept {r['accept']:.3f} expected {r['accept_expected']:.3f} (match rule {r['accept_match_rule']:.3f})")
    g4 = receipt["rejection_generate"]
    print(f"generate with the app sampler: rule={g4.get('accept_rule')} accepted {g4.get('accepted')}/{g4.get('drafted')}")
    print(f"quantized 4-bit: alignment {qalign} qmm engage={receipt['quant_qmm_engaged']} "
          f"greedy diffs {receipt['quant_greedy_diffs']} (stock qmm {receipt['quant_greedy_diffs_stock_qmm']})")
    print(f"app route: {receipt['app_route']} hybrid forward {receipt['hybrid_forward']}")
    print(f"gate off={receipt['gate_off']} identical={receipt['gate_identical']}")
    ok = (receipt["attach"].get("attached") and receipt["trunk_exact"] and receipt["greedy_identical"]
          and receipt["chain_agreement"] == 1.0 and receipt["sampled_tv"] < 0.25
          and all(r["tv_rejection"] <= r["tv_floor"] + 0.03 and abs(r["accept"] - r["accept_expected"]) <= 0.03
                  for r in receipt["rejection"].values())
          and receipt["rejection_generate"].get("accept_rule") == "rejection"
          and receipt["quant_qmm_engaged"] > 0
          and qalign["kl_mean"] <= 0.08 and qalign["kl_row"] <= 0.12 and qalign["top1"] >= 0.9
          and receipt["gate_identical"]
          and receipt["app_route"]["model_type"] == "qwen3_5_mtp"
          and receipt["app_route"]["can_speculate"][0] is False
          and "recurrent" in receipt["app_route"]["can_speculate"][1])
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(receipt, fh, indent=1)
        print("receipt:", args.json)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
