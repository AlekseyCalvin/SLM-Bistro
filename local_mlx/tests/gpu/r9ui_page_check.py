"""R9ui verification: live ATHANOR page layout (1440x900 & 1920x1080), interactive controls, plan, map, and run view."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PORT = 7876
CANDIDATE_MODELS = [
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-135M",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen3-0.6B",
]


def find_cached_model() -> str | None:
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    for repo in CANDIDATE_MODELS:
        d = hub / ("models--" + repo.replace("/", "--")) / "snapshots"
        if d.is_dir() and any((snap / "config.json").is_file() for snap in d.iterdir() if snap.is_dir()):
            return repo
    return None


def make_tiny_safetensors_pair(base_root: Path) -> tuple[str, str]:
    """Create two genuine tiny LlamaForCausalLM safetensors checkpoints for fast real MergeKit/Program tests."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, LlamaTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers

    d1, d2 = base_root / "tiny-a", base_root / "tiny-b"
    d1.mkdir(parents=True, exist_ok=True)
    d2.mkdir(parents=True, exist_ok=True)
    vocab = {"<unk>": 0, "<s>": 1, "</s>": 2, "hello": 3, "world": 4, "France": 5, "Paris": 6, "is": 7, "the": 8, "of": 9}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = LlamaTokenizerFast(tokenizer_object=tok, unk_token="<unk>", bos_token="<s>", eos_token="</s>")
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=True,
    )
    for seed, d in enumerate((d1, d2)):
        torch.manual_seed(seed)
        m = LlamaForCausalLM(cfg)
        m.save_pretrained(d, safe_serialization=True)
        fast.save_pretrained(d)
    return str(d1), str(d2)


def ab(session: str, *args: str, timeout: int = 30) -> str:
    cmd = ["agent-browser", "--session", session, *args]
    return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=timeout).strip()


def ab_eval(session: str, expr: str):
    raw = ab(session, "eval", expr)
    try:
        return json.loads(raw)
    except Exception:
        return raw


def wait_server(url: str, proc: subprocess.Popen | None = None) -> None:
    for _ in range(90):
        if proc is not None and proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"Lean server exited early ({proc.returncode}): {out[-1200:]}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                d = json.loads(r.read())
                if d.get("ready"):
                    return
        except Exception:
            pass
        time.sleep(0.5)
    out = proc.stdout.read() if (proc and proc.stdout and proc.poll() is not None) else ""
    raise RuntimeError(f"Lean server did not become ready at {url}: {out[-1200:]}")


def wait_job_terminal(session: str, timeout: float = 120.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        st = ab_eval(session, """(() => {
            const s = document.querySelector('.ath .at-status .at-state');
            const err = document.querySelector('.ath .at-status .at-err')?.textContent.trim() || '';
            const log = document.querySelector('.ath .at-log')?.textContent.trim() || '';
            return s ? { cls: s.className, text: s.textContent.trim(), err, log: log.slice(-400) } : null;
        })()""")
        if st and st.get("text") in ("done", "error", "stopped"):
            return st
        time.sleep(0.5)
    raise TimeoutError("ATHANOR job did not reach terminal state in time")


def main() -> int:
    # Respect Ground rule 5: ensure external GPU lock is free before running child model jobs (child jobs acquire _gpu_lease themselves).
    lock_path = Path("/tmp/bistro-gpu.lock")
    wait_start = time.monotonic()
    while lock_path.exists():
        if time.monotonic() - wait_start > 120:
            raise TimeoutError("/tmp/bistro-gpu.lock held for >120s")
        time.sleep(0.5)

    root_parent = Path("/Volumes/soonRICO/bistro_local/_test") if Path("/Volumes/soonRICO").exists() else Path(tempfile.gettempdir())
    root = Path(tempfile.mkdtemp(prefix="bistro-r9ui-", dir=str(root_parent)))
    shots_dir = REPO / "local_mlx" / "docs" / "plans" / "2026-11-13-review"
    shots_dir.mkdir(parents=True, exist_ok=True)

    cached = find_cached_model()
    tiny_a, tiny_b = make_tiny_safetensors_pair(root / "tiny_models")
    model_a = cached or tiny_a
    # For merge, always pair tiny_a + tiny_b (same config/shapes) so CPU mergekit takes <3s cleanly.
    merge_a, merge_b = tiny_a, tiny_b

    env = os.environ.copy()
    env.update(
        PORT=str(PORT),
        BISTRO_PORT=str(PORT),
        BISTRO_LOCAL_ROOT=str(root / "root"),
        BISTRO_SETTINGS_DIR=str(root / "settings"),
        BISTRO_FAST_DIR=str(root / "fast"),
        BISTRO_WORK_DIR=str(root / "work"),
        PYTHONPATH=str(REPO / "local_mlx"),
        TOKENIZERS_PARALLELISM="false",
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "bistro_local.lean.server"],
        cwd=str(REPO),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    session = f"r9ui-check-{os.getpid()}"
    report: dict = {"model_used": model_a, "viewports": {}, "functional": {}}

    try:
        wait_server(f"http://127.0.0.1:{PORT}/api/health", proc)
        ab(session, "open", f"http://127.0.0.1:{PORT}/")
        ab(session, "wait", ".nx-tab[data-mod='athanor']")

        # 1. Verify tab placement: after NLA, before MANAGER
        tabs = ab_eval(session, """(() => [...document.querySelectorAll('#tabs .nx-tab')].map(b => b.dataset.mod))()""")
        nla_i = tabs.index("nla")
        ath_i = tabs.index("athanor")
        mgr_i = tabs.index("manager")
        assert nla_i < ath_i < mgr_i, f"Unexpected tab order: {tabs}"
        report["tab_order"] = tabs

        ab_eval(session, """(() => { document.querySelector('#tabs .nx-tab[data-mod="athanor"]')?.click(); })()""")
        ab(session, "wait", ".nx-mod.ath .nx-rail")
        time.sleep(0.8)

        # 2. Check all 4 sections at 1440x900 and 1920x1080
        # Populate base model + preset on Program before measuring so Concepts table + Program rules are present
        ab_eval(session, f"""(() => {{
            document.querySelector('.ath .nx-rail-i[data-sec="program"]')?.click();
            const secP = document.querySelector('.ath .ath-pane-program');
            const baseIn = secP.querySelector('input[placeholder*="Menu"]');
            if (baseIn) {{ baseIn.value = {json.dumps(model_a)}; baseIn.dispatchEvent(new Event('input', {{ bubbles: true }})); }}
        }})()""")
        time.sleep(0.2)
        ab_eval(session, """(() => { document.querySelector('.ath .ath-pane-program .ath-g3 .nx-combo-btn')?.click(); })()""")
        time.sleep(0.3)
        ab_eval(session, """(() => {
            const opt = [...document.querySelectorAll('#layer [role="option"]')].find(o => o.textContent.trim().includes('Concept steering'));
            if (opt) opt.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
            else document.body.dispatchEvent(new MouseEvent('mousedown', { bubbles: true }));
        })()""")
        time.sleep(1.2)

        for width, height in ((1440, 900), (1920, 1080)):
            ab(session, "set", "viewport", str(width), str(height))
            vp_key = f"{width}x{height}"
            report["viewports"][vp_key] = {}
            for sec in ("merge", "program", "agent", "map"):
                ab_eval(session, f"""(() => {{
                    document.querySelector('.ath .nx-rail-i[data-sec="{sec}"]')?.click();
                    window.dispatchEvent(new Event('resize'));
                }})()""")
                time.sleep(0.45)
                if sec == "map":
                    time.sleep(0.8)
                metrics = ab_eval(session, """(() => {
                    const docOverflowY = document.documentElement.scrollHeight - window.innerHeight;
                    const docOverflowX = document.documentElement.scrollWidth - window.innerWidth;
                    const inspB = document.querySelector('.ath .nx-insp-b');
                    const inspOverflow = inspB ? (inspB.scrollHeight - inspB.clientHeight) : -1;
                    const tas = [...document.querySelectorAll('.ath .sl-pane:not(.off) textarea')].map(t => ({
                        h: Math.round(t.getBoundingClientRect().height),
                        rows: t.rows,
                    }));
                    const tinyFonts = [...document.querySelectorAll('.ath .sl-pane:not(.off) *')]
                        .filter(el => el.children.length === 0 && el.textContent.trim().length > 0 && el.offsetParent !== null)
                        .map(el => ({ t: el.textContent.trim().slice(0, 24), px: parseFloat(getComputedStyle(el).fontSize) }))
                        .filter(x => x.px < 13.0);
                    const railBtns = [...document.querySelectorAll('.ath .nx-rail-i')].map(b => ({
                        sec: b.dataset.sec, w: Math.round(b.getBoundingClientRect().width), h: Math.round(b.getBoundingClientRect().height)
                    }));
                    return {
                        docOverflowY,
                        docOverflowX,
                        inspScrollH: inspB?.scrollHeight || 0,
                        inspClientH: inspB?.clientHeight || 0,
                        inspOverflow,
                        tas,
                        tinyFonts,
                        railBtns,
                        mapCells: document.querySelectorAll('.ath .ath-c:not(.ath-sw)').length,
                    };
                })()""")
                report["viewports"][vp_key][sec] = metrics
                if width == 1440:
                    ab(session, "screenshot", str(shots_dir / f"r9ui-{sec}-{vp_key}.png"))
        overflow_failures = []
        for vp_key, secs in report["viewports"].items():
            for sec, metrics in secs.items():
                if metrics["docOverflowY"] > 1 or metrics["docOverflowX"] > 1 or metrics["inspOverflow"] > 1 or metrics["tinyFonts"]:
                    overflow_failures.append((vp_key, sec, metrics))
        assert not overflow_failures, f"Layout overflow/tiny font failures:\n{json.dumps(overflow_failures, indent=2)}"

        # 3. Functional: _k uniqueness on Models table + gradient param + Plan check
        ab(session, "set", "viewport", "1440", "900")
        ab_eval(session, """(() => {
            document.querySelector('.ath .nx-rail-i[data-sec="merge"]')?.click();
        })()""")
        time.sleep(0.3)
        k_check = ab_eval(session, f"""(() => {{
            const sec = document.querySelector('.ath .ath-pane-merge');
            const rows = [...sec.querySelectorAll('.fx:not(.off) .fx-rows .fx-r:not(.head)')];
            const in0 = rows[0]?.querySelector('input');
            const in1 = rows[1]?.querySelector('input');
            in0.value = {json.dumps(merge_a)};
            in0.dispatchEvent(new Event('change', {{ bubbles: true }}));
            in1.value = {json.dumps(merge_b)};
            in1.dispatchEvent(new Event('change', {{ bubbles: true }}));
            const baseIn = sec.querySelector('.nx-grid input[placeholder*="org/model"]');
            if (baseIn) {{
                baseIn.value = {json.dumps(merge_a)};
                baseIn.dispatchEvent(new Event('input', {{ bubbles: true }}));
            }}
            // t parameter (visible text input for active method)
            const pT = sec.querySelector('.ath-shared-box .fx:not(.off) input');
            if (pT) {{ pT.value = '0, 0.5, 1'; pT.dispatchEvent(new Event('input', {{ bubbles: true }})); }}
            const outIn = sec.querySelector('.ath-g3 input[type="text"]');
            if (outIn) {{ outIn.value = 'r9ui-tiny-merge'; outIn.dispatchEvent(new Event('input', {{ bubbles: true }})); }}
            return {{ rowCount: rows.length, val0: in0.value, val1: in1.value }};
        }})()""")
        assert k_check["rowCount"] == 2 and k_check["val0"] == merge_a and k_check["val1"] == merge_b, k_check
        report["functional"]["unique_rows"] = k_check

        # Click Check plan and wait for subprocess result
        ab_eval(session, """(() => { document.querySelector('.ath .ath-plan button')?.click(); })()""")
        plan_txt = ""
        for _ in range(40):
            time.sleep(0.5)
            plan_txt = ab_eval(session, """(() => document.querySelector('.ath .ath-plan')?.textContent.trim())()""")
            if "Checking" not in plan_txt:
                break
        assert "Plan ok" in plan_txt, f"Expected Plan ok, got: {plan_txt}"
        report["functional"]["plan"] = plan_txt

        # 4. Run real no-prompt Merge (verifies no empty compare block & registered ID shown)
        ab_eval(session, """(() => {
            const btn = [...document.querySelectorAll('.ath .nx-stage-h button')].find(b => /Merge/i.test(b.textContent));
            btn?.click();
        })()""")
        term_merge = wait_job_terminal(session, timeout=120.0)
        assert term_merge["text"] == "done", f"Merge job ended with: {term_merge}"
        time.sleep(0.5)
        merge_out = ab_eval(session, """(() => ({
            hasCmp: !!document.querySelector('.ath .ath-cmp'),
            kv: [...document.querySelectorAll('.ath .ath-out .at-kv > *')].map(e => e.textContent.trim()),
            btns: [...document.querySelectorAll('.ath .ath-out button')].map(b => b.textContent.trim()),
        }))()""")
        assert merge_out["hasCmp"] is False, f"No-prompt merge should not show comparison: {merge_out}"
        assert "Library id" in merge_out["kv"] and "Open in BISTRO" in merge_out["btns"] and "Evaluate in SALON" in merge_out["btns"], merge_out
        report["functional"]["no_prompt_merge"] = merge_out

        # 5. Run real Program edit with compare prompts on model_a (skip block) & check compare rows + registered ID
        ab_eval(session, f"""(() => {{
            document.querySelector('.ath .nx-rail-i[data-sec="program"]')?.click();
            const sec = document.querySelector('.ath .ath-pane-program');
            const baseIn = sec.querySelector('input[placeholder*="Menu"]');
            baseIn.value = {json.dumps(model_a)}; baseIn.dispatchEvent(new Event('input', {{ bubbles: true }}));
            // Clear preset concepts before running plain skip rule
            sec.querySelectorAll('.ath-rows-box .fx-rm').forEach(b => b.click());
            const prog = sec.querySelector('.ath-prog-box textarea');
            prog.value = 'layers.5-8 skip'; prog.dispatchEvent(new Event('input', {{ bubbles: true }}));
            const lenIn = sec.querySelector('.ath-g3 input[type="number"]');
            if (lenIn) {{ lenIn.value = '24'; lenIn.dispatchEvent(new Event('input', {{ bubbles: true }})); }}
            const tas = [...sec.querySelectorAll('.ath-prompts textarea')];
            tas[0].value = 'The sea smelled of'; tas[0].dispatchEvent(new Event('input', {{ bubbles: true }}));
            tas[1].value = '2 + 2 equals'; tas[1].dispatchEvent(new Event('input', {{ bubbles: true }}));
            const outIn = sec.querySelector('.ath-g3 input[type="text"]');
            outIn.value = 'r9ui-edit-compare'; outIn.dispatchEvent(new Event('input', {{ bubbles: true }}));
        }})()""")
        time.sleep(1.0)
        ab_eval(session, """(() => {
            const btn = [...document.querySelectorAll('.ath .nx-stage-h button')].find(b => /Run program/i.test(b.textContent));
            btn?.click();
        })()""")
        term_edit = wait_job_terminal(session, timeout=120.0)
        assert term_edit["text"] == "done", f"Edit job ended with: {term_edit}"
        time.sleep(0.5)
        edit_out = ab_eval(session, """(() => ({
            rows: document.querySelectorAll('.ath .ath-cmp .ath-row').length,
            pairs: document.querySelectorAll('.ath .ath-cmp .ath-pair').length,
            kv: [...document.querySelectorAll('.ath .ath-out .at-kv > *')].map(e => e.textContent.trim()),
            btns: [...document.querySelectorAll('.ath .ath-out button')].map(b => b.textContent.trim()),
        }))()""")
        assert edit_out["rows"] == 2 and edit_out["pairs"] == 2 and "Open in BISTRO" in edit_out["btns"] and "Evaluate in SALON" in edit_out["btns"], edit_out
        report["functional"]["program_edit_compare"] = edit_out
        ab(session, "screenshot", str(shots_dir / "r9ui-run-compare-1440x900.png"))

        # 5b. Check Weight Map interactive inspector + global embed chip
        ab_eval(session, """(() => {
            document.querySelector('.ath .nx-rail-i[data-sec="program"]')?.click();
            const prog = document.querySelector('.ath .ath-pane-program .ath-prog-box textarea');
            prog.value = 'layers.1-2 skip\\nembed mix 0.5';
            prog.dispatchEvent(new Event('input', { bubbles: true }));
            document.querySelector('.ath .nx-rail-i[data-sec="map"]')?.click();
        })()""")
        time.sleep(1.2)
        clicked_cell = ab_eval(session, """(() => {
            const cell = document.querySelector('.ath .ath-grid .ath-c.on');
            if (!cell) return false;
            cell.click();
            return true;
        })()""")
        assert clicked_cell, "Expected at least one highlighted .ath-c.on cell in Weight Map"
        time.sleep(0.25)
        map_check = ab_eval(session, """(() => {
            const inspectTxt = document.querySelector('.ath .ath-map-inspect')?.textContent.trim() || '';
            const embedOn = [...document.querySelectorAll('.ath .ath-map-bar .at-tag.on')].map(x => x.textContent.trim());
            const inspB = document.querySelector('.ath .nx-insp-b');
            return {
                inspectTxt,
                embedOn,
                inspOverflow: inspB ? (inspB.scrollHeight - inspB.clientHeight) : -1,
            };
        })()""")
        assert "F32" in map_check["inspectTxt"] or "BF16" in map_check["inspectTxt"] or "F16" in map_check["inspectTxt"], map_check
        assert "embed" in map_check["embedOn"] and map_check["inspOverflow"] <= 1, map_check
        report["functional"]["map_inspect"] = map_check
        ab(session, "screenshot", str(shots_dir / "r9ui-map-populated-1440x900.png"))

        # 5c. Check terminal `stopped` event + reason rendering via a stopped job record in work/athanor
        stopped_dir = root / "root" / "work" / "athanor" / "20261114-000000-edit-stoptest"
        stopped_dir.mkdir(parents=True, exist_ok=True)
        (stopped_dir / "spec.json").write_text(json.dumps({"kind": "edit", "name": "r9ui-stopped-check"}))
        (stopped_dir / "events.jsonl").write_text(
            json.dumps({"t": 1.0, "kind": "stage", "text": "editing weights"}) + "\n"
            + json.dumps({"t": 2.0, "kind": "stopped", "text": "Stopped by the person"}) + "\n"
        )
        (stopped_dir / "finalized").touch()
        ab_eval(session, "window.location.reload()")
        ab(session, "wait", ".nx-tab[data-mod='athanor']")
        ab_eval(session, """document.querySelector('#tabs .nx-tab[data-mod="athanor"]')?.click()""")
        ab(session, "wait", ".nx-mod.ath .at-jobs .at-job")
        time.sleep(0.8)
        stopped_chk = ab_eval(session, """(() => {
            const jb = [...document.querySelectorAll('.ath .at-jobs .at-job')].find(b => b.textContent.includes('r9ui-stopped-check'));
            if (!jb) return { found: false };
            jb.click();
            return { found: true };
        })()""")
        time.sleep(0.6)
        stopped_state = ab_eval(session, """(() => ({
            badge: document.querySelector('.ath .at-status .at-state')?.textContent.trim() || '',
            warn: document.querySelector('.ath .at-status .at-warn')?.textContent.trim() || '',
        }))()""")
        assert stopped_chk["found"] and stopped_state["badge"] == "stopped" and "Stopped" in stopped_state["warn"], (stopped_chk, stopped_state)
        report["functional"]["stopped_event"] = stopped_state

        # 5d. Verify Open in BISTRO button from the completed edit job
        ab_eval(session, """(() => {
            const jb = [...document.querySelectorAll('.ath .at-jobs .at-job')].find(b => b.textContent.includes('r9ui-edit-compare'));
            jb?.click();
        })()""")
        time.sleep(0.6)
        bistro_nav = ab_eval(session, """(() => {
            const regId = document.querySelector('.ath .ath-out .at-kv b')?.textContent.trim() || '';
            const openBtn = [...document.querySelectorAll('.ath .ath-out button')].find(b => b.textContent.trim() === 'Open in BISTRO');
            openBtn?.click();
            return { regId };
        })()""")
        time.sleep(0.5)
        active_tab = ab_eval(session, """(() => ({
            tab: document.querySelector('#tabs .nx-tab[aria-selected="true"]')?.dataset.mod || '',
            chosen: document.querySelector('#bar-model .nx-combo-btn')?.textContent.trim() || '',
        }))()""")
        assert active_tab["tab"] == "bistro" and "r9ui-edit-compare" in active_tab["chosen"], (bistro_nav, active_tab)
        report["functional"]["open_in_bistro"] = { **bistro_nav, **active_tab }

        # 6. Check errors
        errs = ab(session, "errors")
        assert not errs, f"Browser errors: {errs}"
        report["errors"] = errs
        print(json.dumps(report, indent=2))
        return 0
    finally:
        try:
            subprocess.run(["agent-browser", "--session", session, "close"], timeout=10, capture_output=True)
        except Exception:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
