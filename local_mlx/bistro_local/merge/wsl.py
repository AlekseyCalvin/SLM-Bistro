"""The weight-space rule language: `<selector> <op> [args]`, one rule per line, applied in order.

  mix a [donor]       w += a·(donor − w)            merging / task arithmetic (a<0 negates, a>1 extrapolates)
  scale k             w *= k
  zero                w = 0
  noise s [seed]      w *= 1 + s·N(0,1)
  skip                a block becomes the identity on the residual stream (its attention and MLP outputs are zeroed)
  zero-heads a-b      attention heads a..b write nothing (their input columns of o_proj are zeroed)
  steer concept c     MLP output gains c·u on every token: W += c·outer(u, ā/|ā|²) on mlp.down_proj
  ablate concept [k]  the module no longer writes along u:  W ← W − k·û ûᵀ W   (o_proj, down_proj)
  inject word c       value-bias deltas so attention adds c·unit(E[word]) at every position (models with v_proj bias)

`concept` names a direction measured on the model itself (probe.concept): the mean residual state on prompts that
carry the concept minus the mean on prompts that do not. Lines starting with # are comments.

Edits read and write safetensors directly. Shards the program does not touch are copied unchanged, and the output
holds `athanor_edit.json`: the program, its inputs, and for every edited tensor the number of changed entries, the
relative change and the base / edited SHA-256 (the form of the Astra edit release), so the edit can be checked and
reproduced.
"""
from __future__ import annotations

import hashlib
import json
import math
import shlex
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import names as N

OPS = {
    "mix": "w += a·(donor − w): merging and task arithmetic",
    "scale": "w *= k",
    "zero": "w = 0",
    "noise": "w *= 1 + s·N(0,1)",
    "skip": "the block becomes the identity on the residual stream",
    "zero-heads": "attention heads a..b write nothing",
    "steer": "MLP output gains c·u on every token (rank-one edit of down_proj)",
    "ablate": "the module no longer writes along the concept direction",
    "inject": "attention adds c·unit(E[word]) at every position (needs a v_proj bias)",
}
_FLOAT = {"F32", "F16", "BF16"}
STEADY_UNITS = 32
_OUT = ("attn.o_proj.", "attn.out_proj.", "attn.c_proj.", "attn.dense.", "mlp.down_proj.", "mlp.c_proj.",
        "mlp.dense_4h_to_h.", "mlp.fc2.", "mlp.w2.", "feed_forward.w2.", "linear_attn.out_proj.")


@dataclass
class Rule:
    line: int
    selector: str
    op: str
    args: list[str] = field(default_factory=list)


def parse(program: str) -> list[Rule]:
    if not isinstance(program, str): raise ValueError('A program must be text')
    rules = []
    for i, raw in enumerate(program.splitlines(), 1):
        try:
            parts = shlex.split(raw, comments=True)
        except ValueError as exc:
            raise ValueError(f"line {i}: {exc}") from None
        if not parts:
            continue
        if len(parts) < 2:
            raise ValueError(f"line {i}: a rule is `<selector> <op> [args]`")
        sel, op, args = parts[0], parts[1].lower(), parts[2:]
        N.check_selector(sel)
        if op not in OPS:
            raise ValueError(f"line {i}: unknown op `{op}` (one of {', '.join(OPS)})")
        need = {"mix": (1, 2), "scale": (1, 1), "zero": (0, 0), "noise": (1, 2), "skip": (0, 0), "zero-heads": (1, 1),
                "steer": (2, 2), "ablate": (1, 2), "inject": (2, 2)}[op]
        if not need[0] <= len(args) <= need[1]:
            raise ValueError(f"line {i}: `{op}` takes {need[0]}–{need[1]} arguments")
        try:
            numeric = args[:1] if op in ('mix', 'scale', 'noise') else args[1:2] if op in ('steer', 'ablate', 'inject') else []
            if any(not math.isfinite(float(v)) for v in numeric):
                raise ValueError('coefficients must be finite')
            if op == 'noise':
                if float(args[0]) < 0: raise ValueError('noise strength must be nonnegative')
                if len(args) > 1: int(args[1])
            if op == 'mix' and len(args) > 1 and int(args[1]) < 1:
                raise ValueError('donors are numbered from 1')
            if op == 'zero-heads':
                lo, hi = _range(args[0])
                if not 0 <= lo <= hi: raise ValueError('heads need an increasing nonnegative range')
        except ValueError as exc:
            raise ValueError(f"line {i}: {exc}") from None
        rules.append(Rule(i, sel, op, args))
    if not rules:
        raise ValueError('The program has no rules')
    return rules


def concepts_used(rules: list[Rule]) -> list[str]:
    return sorted({r.args[0] for r in rules if r.op in ("steer", "ablate")})


def _header(f: Path) -> dict:
    with f.open("rb") as s:
        n = int.from_bytes(s.read(8), "little")
        if not 2 <= n <= min(100_000_000, f.stat().st_size - 8):
            raise ValueError(f"{f.name}: invalid safetensors header length")
        head = json.loads(s.read(n))
    head.pop("__metadata__", None)
    return head


# ── checkpoints ─────────────────────────────────────────────────────────────────────────────────────────────────
class Checkpoint:
    """A folder of safetensors shards, read tensor by tensor."""

    def __init__(self, folder: str | Path):
        self.dir = Path(folder)
        idx = sorted(f for f in self.dir.glob("*.safetensors.index.json") if not f.name.startswith('._'))
        if idx:
            wm = json.loads(idx[0].read_text())["weight_map"]
            if not wm or any(Path(v).name != v or v.startswith('.') for v in wm.values()):
                raise ValueError('Checkpoint index must name shards in its own folder')
            self.where = {k: self.dir / v for k, v in wm.items()}
        else:
            files = sorted(f for f in self.dir.glob("*.safetensors") if not f.name.startswith("._"))
            if not files:
                raise ValueError(f"{self.dir} has no safetensors weights")
            self.where = {}
            for f in files:   # headers only: the host lists tensors without importing torch
                for k in _header(f):
                    if k in self.where: raise ValueError(f'Duplicate tensor {k} in checkpoint shards')
                    self.where[k] = f
        self.canon = {k: N.canonical(k) for k in self.where}
        self.by_canon = {}
        for k, c in self.canon.items():
            self.by_canon.setdefault(c, k)
        self.config = json.loads((self.dir / "config.json").read_text()) if (self.dir / "config.json").is_file() else {}
        self._dtypes = None

    def dtypes(self) -> dict:
        if self._dtypes is None:
            out = {}
            headers = {}
            for f in set(self.where.values()):
                headers[f] = _header(f)
                out.update({k: (v["dtype"], v["shape"]) for k, v in headers[f].items()})
            self._dtypes = out
            for k, f in self.where.items():
                if k not in headers[f]: raise ValueError(f'{f.name}: indexed tensor {k} is missing')
        return self._dtypes

    def get(self, name: str):
        from safetensors import safe_open
        with safe_open(self.where[name], "pt") as h:
            return h.get_tensor(name)

    def text_config(self) -> dict:
        c = self.config
        return c.get("text_config") or c.get("language_config") or c

    def select(self, selector: str) -> list[str]:
        return [k for k, c in self.canon.items() if N.matches(selector, c)]


def resolve(repo: str) -> Path:
    """A local folder for a library id, a Hub id or a path (Hub downloads keep weights, configs and tokenizer only)."""
    p = Path(repo).expanduser()
    if p.is_dir():
        return p
    try:
        from .. import library
        hit = library.locate(repo)
        if hit:
            return Path(hit)
    except Exception:
        pass
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, allow_patterns=["*.safetensors", "*.safetensors.index.json", "*.json", "*.model",
                                                        "*.txt", "*.tiktoken", "*.jinja", "*.py"]))


# ── ops ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def _heads(cfg: dict) -> tuple[int, int, int]:
    h = int(cfg.get("num_attention_heads") or cfg.get("n_head") or 0)
    kv = int(cfg.get("num_key_value_heads") or h)
    hid = int(cfg.get("hidden_size") or cfg.get("n_embd") or 0)
    hd = int(cfg.get("head_dim") or (hid // h if h else 0))
    return h, kv, hd


def _is_out(path: str) -> bool:
    rest = path.split(".", 2)[2] if path.startswith("layers.") else path
    return rest.startswith(_OUT) and path.endswith(".weight")


def targets(rule: Rule, paths: list[str]) -> list[str]:
    """Stored tensors an operation writes; shared by preview and execution checks."""
    hit = [p for p in paths if N.matches(rule.selector, p)]
    if rule.op in ('skip', 'ablate'):
        return [p for p in hit if _is_out(p) or (rule.op == 'skip' and p.endswith('.bias') and _is_out(p[:-5]+'.weight'))]
    if rule.op == 'steer': return [p for p in hit if p.endswith('mlp.down_proj.weight')]
    if rule.op == 'zero-heads':
        return [p for p in hit if p.split('.',2)[-1] in ('attn.o_proj.weight','attn.out_proj.weight','attn.c_proj.weight','attn.dense.weight')]
    if rule.op == 'inject':
        layers = {N.layer_of(p) for p in hit}
        return [p for p in paths if N.layer_of(p) in layers and p.endswith('attn.v_proj.bias')]
    return hit


def _range(text: str) -> tuple[int, int]:
    import re
    if not re.fullmatch(r'\d+(?:-\d+)?', text):
        raise ValueError('A head range is an index or a-b')
    a, _, b = text.partition("-")
    return int(a), int(b or a)


class Editor:
    def __init__(self, base: Checkpoint, donors: list[Checkpoint], concepts: dict, tokenizer=None, log=print):
        self.base, self.donors, self.concepts, self.tok, self.log = base, donors, concepts, tokenizer, log
        self.cur: dict = {}      # name → float32 tensor being edited
        self.touched: dict = {}  # name → list of rule lines

    def _w(self, name: str):
        if name not in self.cur:
            dt = self.base.dtypes()[name][0]
            if dt not in _FLOAT:
                raise ValueError(f"{name} is stored as {dt}: weight-space edits need float weights (use an unquantized base)")
            self.cur[name] = self.base.get(name).float()
        return self.cur[name]

    def _mark(self, name: str, rule: Rule):
        self.touched.setdefault(name, []).append(rule.line)

    def _matrix(self, name: str):
        """Output-by-input view, including GPT-2's transposed Conv1D storage."""
        w = self._w(name)
        return w.T if self.base.text_config().get('model_type', self.base.config.get('model_type')) == 'gpt2' and '.c_proj.weight' in name else w

    def apply(self, rule: Rule):
        import torch
        names = self.base.select(rule.selector)
        if not names and rule.op != "skip":
            raise ValueError(f"line {rule.line}: `{rule.selector}` matches no tensor")
        cfg = self.base.text_config()
        op, a = rule.op, rule.args
        if op == "mix":
            k = float(a[0])
            di = int(a[1]) - 1 if len(a) > 1 else 0
            if not 0 <= di < len(self.donors):
                raise ValueError(f'line {rule.line}: donor {di + 1} is not available')
            d = self.donors[di]
            if d is None:
                raise ValueError(f"line {rule.line}: `mix` needs a donor model")
            for n in names:
                dn = n if n in d.where else d.by_canon.get(self.base.canon[n])
                if dn is None:
                    raise ValueError(f"line {rule.line}: the donor has no tensor for {n}")
                if d.dtypes()[dn][0] not in _FLOAT:
                    raise ValueError(f'line {rule.line}: donor tensor {dn} needs float weights')
                w, dw = self._w(n), d.get(dn).float()
                if dw.shape != w.shape:
                    raise ValueError(f"line {rule.line}: {n} is {tuple(w.shape)} here and {tuple(dw.shape)} in the donor")
                w.add_(dw.sub_(w), alpha=k)
                self._mark(n, rule)
        elif op == "scale":
            for n in names:
                self._w(n).mul_(float(a[0])); self._mark(n, rule)
        elif op == "zero":
            for n in names:
                self._w(n).zero_(); self._mark(n, rule)
        elif op == "noise":
            g = torch.Generator().manual_seed(int(a[1]) if len(a) > 1 else 0)
            for n in names:
                w = self._w(n)
                w.mul_(1 + float(a[0]) * torch.randn(w.shape, generator=g)); self._mark(n, rule)
        elif op == "skip":
            outs = [n for n in names if _is_out(self.base.canon[n]) or (self.base.canon[n].endswith(".bias") and _is_out(self.base.canon[n][:-5] + ".weight"))]
            if not outs:
                raise ValueError(f"line {rule.line}: `skip` found no attention/MLP output projection under `{rule.selector}`")
            for n in outs:
                self._w(n).zero_(); self._mark(n, rule)
        elif op == "zero-heads":
            lo, hi = _range(a[0])
            h, _, hd = _heads(cfg)
            outs = [n for n in names if self.base.canon[n].split(".", 2)[-1].startswith(("attn.o_proj.weight", "attn.out_proj.weight", "attn.c_proj.weight", "attn.dense.weight"))]
            if not outs or not hd:
                raise ValueError(f"line {rule.line}: `zero-heads` needs attention output projections and a known head size")
            if not (0 <= lo <= hi < h):
                raise ValueError(f"line {rule.line}: heads run 0–{h - 1}")
            for n in outs:
                w = self._matrix(n)
                if w.ndim != 2 or w.shape[1] != h * hd:
                    raise ValueError(f'{n}: projection input width differs from heads × head size')
                w[:, lo * hd:(hi + 1) * hd] = 0; self._mark(n, rule)
        elif op in ("steer", "ablate"):
            c = self.concepts.get(a[0])
            if c is None:
                raise ValueError(f"line {rule.line}: concept `{a[0]}` is not defined")
            u = c["u"].float()
            k = float(a[1]) if len(a) > 1 else (1.0 if op == "ablate" else None)
            outs = [n for n in names if (self.base.canon[n].endswith("mlp.down_proj.weight") if op == "steer" else _is_out(self.base.canon[n]))]
            if not outs:
                raise ValueError(f"line {rule.line}: `{op}` found no {'mlp.down_proj' if op == 'steer' else 'output projection'} under `{rule.selector}`")
            for n in outs:
                w = self._matrix(n)
                if w.shape[0] != u.shape[0]:
                    raise ValueError(f"line {rule.line}: concept `{a[0]}` has width {u.shape[0]}, {n} writes {w.shape[0]}")
                if op == "steer":
                    li = N.layer_of(self.base.canon[n])
                    abar = c["a"].get(li)
                    if abar is None:
                        raise ValueError(f"line {rule.line}: concept `{a[0]}` has no MLP input mean for layer {li}")
                    abar = abar.float()
                    sd = (c.get("sd") or {}).get(li)
                    if sd is not None:
                        # Write through the steadiest units only: those whose input is reliably far from zero. Over all
                        # units, x·ā/|ā|² is 1 on average but swings widely token to token in small models, and the
                        # "bias" becomes noise. Over steady units it stays close to 1.
                        stab = abar.abs() / sd.float().clamp_min(1e-6)
                        J = torch.topk(stab, k=min(STEADY_UNITS, stab.numel())).indices
                        v = torch.zeros_like(abar)
                        v[J] = abar[J] / abar[J].pow(2).sum().clamp_min(1e-12)
                    else:
                        v = abar / abar.pow(2).sum().clamp_min(1e-12)
                    sink = (c.get("sink") or {}).get(li)
                    if sink is not None:
                        # The first position (attention sink) feeds this MLP an input hundreds of times larger than
                        # other tokens'; any v it does not cancel writes a huge vector there and breaks the model.
                        # Make v blind to it, then rescale so an ordinary token still reads 1.
                        sink = sink.float()
                        v = v - (sink @ v) / sink.pow(2).sum().clamp_min(1e-12) * sink
                        response = abar @ v
                        if response.abs() < 1e-6:
                            raise ValueError(f'line {rule.line}: the ordinary input is parallel to the attention sink')
                        v = v / response
                    w.add_(torch.outer(u, v), alpha=k)
                else:
                    uh = u / u.norm().clamp_min(1e-12)
                    w.sub_(torch.outer(uh, uh @ w), alpha=k)
                self._mark(n, rule)
        elif op == "inject":
            if self.tok is None:
                raise ValueError(f"line {rule.line}: `inject` needs the model's tokenizer")
            h, kv, hd = _heads(cfg)
            ids = self.tok.encode(" " + a[0], add_special_tokens=False)
            emb_name = self.base.by_canon.get("embed")
            if not ids or emb_name is None or not h or not kv or not hd or h % kv:
                raise ValueError(f'line {rule.line}: inject needs token ids, embeddings and valid attention geometry')
            E = self.cur.get(emb_name) if emb_name in self.cur else self.base.get(emb_name).float()
            s = E[ids].mean(0)
            s = float(a[1]) * s / s.norm().clamp_min(1e-12)
            layers = sorted({N.layer_of(self.base.canon[n]) for n in names if N.layer_of(self.base.canon[n]) is not None})
            if not layers: raise ValueError(f'line {rule.line}: inject selects no block')
            for li in layers:
                o = self.base.by_canon.get(f"layers.{li}.attn.o_proj.weight")
                vb = self.base.by_canon.get(f"layers.{li}.attn.v_proj.bias")
                if o is None or vb is None:
                    raise ValueError(f"line {rule.line}: layer {li} has no v_proj bias; `inject` works only on models that have one")
                Wo = self.cur[o] if o in self.cur else self.base.get(o).float()
                group = h // kv
                M = torch.stack([Wo[:, j * hd:(j + 1) * hd] for j in range(h)], 0)          # h × d × hd
                M = M.view(kv, group, Wo.shape[0], hd).sum(1)                                  # kv × d × hd
                M = M.permute(1, 0, 2).reshape(Wo.shape[0], kv * hd)                         # d × (kv·hd)
                x = torch.linalg.lstsq(M, s.unsqueeze(1), driver='gelsd').solution.squeeze(1)
                self._w(vb).add_(x)
                self._mark(vb, rule)

    def run(self, rules: list[Rule]):
        for r in rules:
            self.apply(r)
            self.log(f"line {r.line}: {r.selector} {r.op} {' '.join(r.args)} → {sum(1 for v in self.touched.values() if r.line in v)} tensors")


def _sha(t) -> str:
    import torch
    b = t.contiguous().view(torch.uint8) if t.dtype != torch.bool else t.contiguous()
    return hashlib.sha256(b.numpy().tobytes()).hexdigest()


def write(editor: Editor, out: str | Path, *, program: str, base_id: str, donor_ids: list[str], concepts: dict,
          log=print) -> dict:
    """Write the edited checkpoint: touched shards rewritten, the rest copied, plus `athanor_edit.json`."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    base = editor.base
    out = Path(out)
    for ck in [base, *editor.donors]:
        if out.resolve() == ck.dir.resolve() or out.resolve() in ck.dir.resolve().parents or ck.dir.resolve() in out.resolve().parents:
            raise ValueError('The output must be separate from every source checkpoint')
    if out.exists(): raise FileExistsError(f'{out} already exists; choose a new output name')
    tmp = out.with_name(out.name + ".partial")
    if tmp.exists():
        raise FileExistsError(f'{tmp} already exists; choose a new output name')
    tmp.mkdir(parents=True)
    try:
        for f in base.dir.iterdir():
            if f.is_file() and not f.name.endswith((".safetensors", ".bin", ".pt", ".pth", ".gguf", ".msgpack", ".h5", ".onnx")) \
                    and not f.name.startswith(("._", "athanor_edit")):
                shutil.copyfile(f, tmp / f.name)
        edited_files = {base.where[n] for n in editor.cur}
        report = []
        for f in sorted(set(base.where.values())):
            if f not in edited_files:
                shutil.copyfile(f, tmp / f.name)
                continue
            tensors, meta = {}, None
            with safe_open(f, "pt") as h:
                meta = h.metadata()
                for k in h.keys():
                    t = h.get_tensor(k)
                    if k in editor.cur:
                        new = editor.cur[k].to(t.dtype)
                        if not torch.isfinite(new.float()).all():
                            raise ValueError(f"{k}: the edit produced non-finite values")
                        diff = (new.view(-1).view(torch.int16 if new.element_size() == 2 else torch.int32)
                                != t.view(-1).view(torch.int16 if t.element_size() == 2 else torch.int32)).sum().item()
                        rel = ((new.float() - t.float()).norm() / t.float().norm().clamp_min(1e-12)).item()
                        report.append({"name": k, "canonical": base.canon[k], "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
                                       "changed_entries": int(diff), "relative_change": rel, "rules": editor.touched.get(k, []),
                                       "base_sha256": _sha(t), "edited_sha256": _sha(new)})
                        t = new
                    tensors[k] = t.contiguous()
            save_file(tensors, tmp / f.name, metadata=meta or {"format": "pt"})
            log(f"rewrote {f.name}")
        manifest = {"tool": "SLM Bistro · ATHANOR", "program": program, "base_model": base_id, "donors": donor_ids,
                    "concepts": {k: {kk: vv for kk, vv in v.items() if kk in ("positive", "negative", "layer")} for k, v in concepts.items()},
                    "tensors": report, "changed_tensors": len(report),
                    "changed_entries_total": sum(r["changed_entries"] for r in report),
                    "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "note": "changed_entries counts entries whose stored bits differ from the base"}
        (tmp / "athanor_edit.json").write_text(json.dumps(manifest, indent=1))
        tmp.rename(out)
        try:
            from .. import paths
            paths.clean_appledouble(out)
        except Exception:
            pass
        return manifest
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def weight_map(folder: str | Path, *, norms: bool = False) -> dict:
    """Every tensor's canonical path, shape and dtype (and Frobenius norm when asked): the page's weight map and the
    agent's view of the model."""
    ck = Checkpoint(folder)
    dt = ck.dtypes()
    rows = []
    for k, c in sorted(ck.canon.items(), key=lambda kv: (N.layer_of(kv[1]) if N.layer_of(kv[1]) is not None else -1, kv[1])):
        d, shape = dt[k]
        row = {"name": k, "path": c, "shape": shape, "dtype": d, "layer": N.layer_of(c), "params": math.prod(shape)}
        if norms and d in _FLOAT:
            row["norm"] = float(ck.get(k).float().norm())
        rows.append(row)
    cfg = ck.text_config()
    h, kv, hd = _heads(cfg)
    return {"tensors": rows, "layers": 1 + max((r["layer"] for r in rows if r["layer"] is not None), default=-1),
            "heads": h, "kv_heads": kv, "head_dim": hd, "hidden": cfg.get("hidden_size"),
            "model_type": ck.config.get("model_type"), "float": all(r["dtype"] in _FLOAT for r in rows)}
