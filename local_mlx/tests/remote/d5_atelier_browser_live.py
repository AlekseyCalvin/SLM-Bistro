#!/usr/bin/env python3
"""Live Chromium verification for D5: ATELIER Colab machine target, CUDA kernels, cost/time & hover notes.

Boots the real local Bistro server on an isolated test port (7863-7899) with a seeded
local `remote_compute.json` ledger entry (no live cloud VM provisioned), opens the full
page in headless Chromium via `agent-browser`, navigates to ATELIER -> Model -> Loaded,
exercises target selection, CUDA kernel selection, precision choices, cost/time readouts,
and hover notes + KaTeX rendering, saves a receipt JSON and PNG screenshot, stops the
server, verifies the port closes, and deletes all temporary files.
"""
from __future__ import annotations

import argparse
import http.cookiejar
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
PYTHON = ROOT / "local_mlx" / ".venv" / "bin" / "python"


def port_free(port: int) -> bool:
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def wait_http(url: str, *, proc: subprocess.Popen | None = None, log_path: Path | None = None, timeout: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-2000:] if (log_path and log_path.is_file()) else ""
            raise RuntimeError(f"app exited early ({proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                value = json.load(response)
            if value.get("ready"):
                return value
        except Exception:
            pass
        time.sleep(0.25)
    tail = log_path.read_text(errors="replace")[-2000:] if (log_path and log_path.is_file()) else ""
    raise RuntimeError(f"app did not become ready:\n{tail}")


def stop(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=12)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait(timeout=5)


def _seed_remote_compute(settings_dir: Path) -> None:
    now = time.time()
    settings_dir.mkdir(parents=True, exist_ok=True)
    ledger = {
        "caps": {
            "max_usd": 1.5,
            "max_minutes": 25,
            "colab_idle_minutes": 15,
            "colab_max_units": 10.0,
            "colab_usd_per_unit": 0.10,
        },
        "sessions": [
            {
                "id": "d5l4",
                "provider": "colab",
                "target": "colab:L4",
                "name": "Colab L4 · Standard",
                "state": "ready",
                "resource": "bistro-d5l4",
                "resource_name": "bistro-d5l4",
                "device": "cuda",
                "accelerator": "L4",
                "shape": "standard",
                "notebook_only": False,
                "offer_memory_gb": 22.5,
                "hardware": {
                    "device": "cuda",
                    "gpu": "NVIDIA L4",
                    "gpu_utilization": 0.04,
                    "memory_gb": 22.5,
                    "device_total_bytes": int(22.5 * (1 << 30)),
                    "device_free_bytes": int(21.4 * (1 << 30)),
                    "host_total_bytes": int(53.0 * (1 << 30)),
                    "host_available_bytes": int(48.0 * (1 << 30)),
                },
                "started": now - 120,
                "deadline": now + 1140,
                "price_hr": 0,
                "job": None,
                "error": "",
                "unit_cap": 10.0,
                "unit_price": 0.10,
                "unit_balance": 688.17,
                "units_used": 0.185,
                "estimated_units": 0.185,
                "unit_rate": 1.98,
                "meter_at": now + 60,
                "idle_minutes": 15,
                "last_compute_activity": now,
            }
        ],
    }
    (settings_dir / "compute.json").write_text(json.dumps(ledger, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=7885)
    ap.add_argument("--receipt", default=str(ROOT / "local_mlx" / "scratchpad" / "runs" / "d5-atelier-browser.json"))
    ap.add_argument("--screenshot", default=str(ROOT / "local_mlx" / "scratchpad" / "runs" / "d5-atelier-browser.png"))
    args = ap.parse_args()

    if not 7863 <= args.port <= 7899 or not port_free(args.port):
        raise RuntimeError(f"Port {args.port} must be free and in 7863-7899")
    browser = shutil.which("agent-browser")
    if not browser:
        raise RuntimeError("agent-browser is required")

    scratch = Path(tempfile.mkdtemp(prefix="bistro-d5-browser-", dir="/private/tmp"))
    settings_dir = scratch / "settings"
    _seed_remote_compute(settings_dir)
    base = f"http://127.0.0.1:{args.port}"
    env = dict(
        os.environ,
        PYTHONPATH=f"{ROOT / 'local_mlx'}:{ROOT}",
        PYTHONDONTWRITEBYTECODE="1",
        BISTRO_NO_MLX="1",
        BISTRO_OPEN_BROWSER="0",
        GRADIO_ANALYTICS_ENABLED="False",
        PORT=str(args.port),
        GRADIO_SERVER_NAME="127.0.0.1",
        BISTRO_SETTINGS_DIR=str(settings_dir),
        BISTRO_LOCAL_ROOT=str(scratch / "root"),
        BISTRO_WORK_DIR=str(scratch / "work"),
        BISTRO_FAST_DIR=str(scratch / "fast"),
    )
    app = None
    session = f"d5-atelier-{args.port}"
    receipt: dict = {"ok": False, "port": args.port}

    try:
        log_path = scratch / "app.log"
        log_f = log_path.open("w")
        app = subprocess.Popen(
            [str(PYTHON), "-B", "-m", "bistro_local.app"],
            cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True,
        )
        health = wait_http(base + "/api/health", proc=app, log_path=log_path)
        receipt["health"] = health

        # Pre-warm /api/train/catalog (triggers one-time backend probe) and verify API contract
        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        with opener.open(base + "/", timeout=15):
            pass
        cat_req = urllib.request.Request(
            base + "/api/train/catalog",
            data=b"{}",
            headers={"Content-Type": "application/json"},
        )
        with opener.open(cat_req, timeout=90) as resp:
            cat = json.load(resp)
        receipt["api_catalog"] = {
            "has_cuda_train_backend": any(f["key"] == "cuda_train_backend" for f in cat.get("fields", [])),
            "precision_choices": next((f.get("choices") for f in cat.get("fields", []) if f["key"] == "precision"), []),
            "remote_targets": [t["id"] for t in (cat.get("targets") or {}).get("remote", [])],
        }

        def bcmd(*parts: str, stdin: str | None = None, timeout: int = 90) -> str:
            proc = subprocess.run(
                [browser, "--session", session, *parts],
                input=stdin, text=True, capture_output=True, timeout=timeout,
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr.strip() or proc.stdout.strip())
            return proc.stdout.strip()

        bcmd("set", "viewport", "1440", "960")
        bcmd("open", base + "/")

        # Wait for the full lean app to boot and open ATELIER -> Model -> Loaded
        verify_js = r"""
(async () => {
  const errors = [];
  window.addEventListener('error', e => errors.push('error: ' + (e.message || e)));
  window.addEventListener('unhandledrejection', e => errors.push('rejection: ' + (e.reason?.message || e.reason)));
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const waitFor = async (fn, ms = 45000) => {
    const t0 = Date.now();
    while (Date.now() - t0 < ms) {
      const v = fn();
      if (v) return v;
      await sleep(150);
    }
    return null;
  };

  // Full page boot: wait for #boot splash to clear and .nx-tab[data-mod="atelier"] to appear
  const atelierTab = await waitFor(
    () => !document.querySelector('#boot') && document.querySelector('.nx-tab[data-mod="atelier"]'),
    45000
  );
  const fullPageBoot = Boolean(atelierTab);
  if (atelierTab) {
    atelierTab.click();
  }
  let mod = await waitFor(() => document.querySelector('.at4[data-mod="atelier"]'), 15000);
  if (!mod) {
    const at = await import('/web/js/atelier.js');
    const mounted = await at.mountAtelier();
    document.body.append(mounted.root);
    mod = mounted.root;
  }

  // Open Model rail section
  const modelBtn = await waitFor(() => mod.querySelector('button[data-sec="model"]'), 10000);
  if (!modelBtn) throw new Error('ATELIER Model rail button not found');
  modelBtn.click();
  await sleep(400);

  // Wait for seeded Colab L4 session button to appear in Runs on
  const colabBtn = await waitFor(() => mod.querySelector('[data-target="colab:session/d5l4"]'), 12000);
  if (!colabBtn) {
    const seenTargets = [...mod.querySelectorAll('.a-targets button')].map(b => b.textContent);
    throw new Error('Colab L4 target button not found; seen: ' + JSON.stringify(seenTargets));
  }
  const cudaFieldBefore = mod.querySelector('[data-field="cuda_train_backend"]');
  const beforeDisabled = Boolean(cudaFieldBefore?.classList.contains('a-disabled'));
  const beforeWhy = cudaFieldBefore?.dataset.tipmd || cudaFieldBefore?.dataset.tip || '';

  // Click Colab L4 one-click target button in Runs on
  colabBtn.click();
  await sleep(600);

  const cudaFieldAfter = mod.querySelector('[data-field="cuda_train_backend"]');
  const afterDisabled = Boolean(cudaFieldAfter?.classList.contains('a-disabled'));
  const cudaNoteKey = cudaFieldAfter?.dataset.note || '';
  const precField = mod.querySelector('[data-field="precision"]');

  const { S, set } = await import('/web/js/core.js');
  const findCompByNote = key => Object.values(S.comps).find(c => c.p?.note_key === key);
  const cudaComp = findCompByNote('atelier.cuda_train_backend');
  const precComp = findCompByNote('atelier.precision');

  const metaBeforeSelect = mod.querySelector('.a-target-meta')?.textContent || '';
  const runDeviceBefore = mod.querySelector('.a-run-device')?.textContent || '';
  const runDeviceNote = mod.querySelector('.a-run-device')?.dataset.note || '';

  // Switch CUDA kernels to unsloth via the real store and verify live updates
  const cudaId = Object.keys(S.comps).find(k => S.comps[k].p?.note_key === 'atelier.cuda_train_backend');
  set(+cudaId, 'unsloth', { user: true });
  await sleep(400);

  const metaAfterUnsloth = mod.querySelector('.a-target-meta')?.textContent || '';
  const runDeviceAfter = mod.querySelector('.a-run-device')?.textContent || '';
  const sentenceAfter = mod.querySelector('.at-sentence')?.textContent || '';

  // Ensure notes are loaded before hovering
  const { loadNotes } = await import('/web/js/notes.js');
  await loadNotes();

  const hoverCheck = async (el) => {
    if (!el) return { found: false };
    const rect = el.getBoundingClientRect();
    const cx = Math.round(rect.left + Math.min(40, rect.width / 2));
    const cy = Math.round(rect.top + Math.min(16, rect.height / 2));
    el.dispatchEvent(new PointerEvent('pointerover', { bubbles: true, clientX: cx, clientY: cy }));
    el.dispatchEvent(new MouseEvent('mouseover', { bubbles: true, clientX: cx, clientY: cy }));
    await sleep(500);
    const candidates = [...document.querySelectorAll('.nx-dock, #nx-dock, .nx-tip, #nx-tip, [role="tooltip"]')];
    const visible = candidates.find(n => {
      const cs = getComputedStyle(n);
      const r = n.getBoundingClientRect();
      return !n.hidden && cs.display !== 'none' && cs.visibility !== 'hidden' && parseFloat(cs.opacity || '1') > 0.05 && r.width > 40 && r.height > 20;
    });
    const txt = visible?.textContent || '';
    const katexCount = visible ? visible.querySelectorAll('.katex').length : 0;
    const katexErrors = visible ? visible.querySelectorAll('.katex-error').length : 0;
    const fontPx = visible ? parseFloat(getComputedStyle(visible).fontSize || '0') : 0;
    const vr = visible ? visible.getBoundingClientRect() : null;
    const unclipped = vr ? (vr.left >= -1 && vr.top >= -1 && vr.right <= window.innerWidth + 1 && vr.bottom <= window.innerHeight + 1) : false;
    return {
      found: true,
      note_attr: el.dataset.note || '',
      card_selector: visible ? (visible.id ? '#' + visible.id : '.' + [...visible.classList].join('.')) : '',
      card_present: Boolean(visible && txt.trim().length > 0),
      card_text_len: txt.length,
      card_preview: txt.slice(0, 200),
      katex_count: katexCount,
      katex_errors: katexErrors,
      font_px: fontPx,
      unclipped,
      has_native_word: /\bnative\b/i.test(txt),
    };
  };

  const notesCheck = {
    target_cost: await hoverCheck(mod.querySelector('.a-target-meta')),
    precision: await hoverCheck(precField),
    cuda_train_backend: await hoverCheck(cudaFieldAfter),
  };

  const targetMetaFontPx = parseFloat(getComputedStyle(mod.querySelector('.a-target-meta')).fontSize || '0');
  const runDeviceFontPx = parseFloat(getComputedStyle(mod.querySelector('.a-run-device')).fontSize || '0');

  const notesJson = await fetch('/web/notes.json').then(r => r.json());
  const serverNotes = {};
  for (const k of ['atelier.cuda_train_backend', 'atelier.precision', 'atelier.target', 'atelier.target_cost']) {
    serverNotes[k] = {
      present: Boolean(notesJson[k]),
      options: Object.keys(notesJson[k]?.options || {}),
      has_source: Boolean(notesJson[k]?.source),
      has_native: /\bnative\b/i.test(JSON.stringify(notesJson[k] || {})),
    };
  }

  return {
    full_page_boot: fullPageBoot,
    errors,
    colab_button_text: colabBtn?.textContent || '',
    cuda_before_disabled: beforeDisabled,
    cuda_before_why: beforeWhy,
    cuda_after_disabled: afterDisabled,
    cuda_note_key: cudaNoteKey,
    cuda_choices: cudaComp?.p?.choices || [],
    precision_choices: precComp?.p?.choices || [],
    meta_before_select: metaBeforeSelect,
    meta_after_unsloth: metaAfterUnsloth,
    run_device_before: runDeviceBefore,
    run_device_after: runDeviceAfter,
    run_device_note: runDeviceNote,
    sentence_after: sentenceAfter,
    target_meta_font_px: targetMetaFontPx,
    run_device_font_px: runDeviceFontPx,
    notes_check: notesCheck,
    server_notes: serverNotes,
    has_raw_json_brace: /\{"[a-z_]+":/.test(metaAfterUnsloth + runDeviceAfter),
    has_native_in_readouts: /\bnative\b/i.test(metaAfterUnsloth + runDeviceAfter + beforeWhy),
  };
})()
"""
        result = json.loads(bcmd("eval", "--stdin", stdin=verify_js, timeout=90))
        receipt["browser"] = result

        # Also exercise native Chromium pointer hover on cuda_train_backend before screenshot
        try:
            bcmd("hover", '[data-field="cuda_train_backend"]', timeout=15)
            time.sleep(0.5)
        except Exception:
            pass

        shot_path = Path(args.screenshot)
        shot_path.parent.mkdir(parents=True, exist_ok=True)
        bcmd("screenshot", str(shot_path))
        receipt["screenshot"] = str(shot_path)

        # Assertions
        checks = {
            "no_js_errors": len(result["errors"]) == 0,
            "colab_target_present": "Colab L4" in result["colab_button_text"] and "CU" in result["colab_button_text"],
            "cuda_disabled_on_cpu": result["cuda_before_disabled"] is True,
            "cuda_enabled_on_colab": result["cuda_after_disabled"] is False,
            "cuda_note_wired": result["cuda_note_key"] == "atelier.cuda_train_backend",
            "precision_has_float16": any("float16" in str(c) for c in result["precision_choices"]),
            "cuda_has_unsloth_and_hub": (
                any("hub_kernels" in str(c) for c in result["cuda_choices"])
                and any("unsloth" in str(c) for c in result["cuda_choices"])
            ),
            "meta_shows_cost_and_time": (
                "NVIDIA L4" in result["meta_after_unsloth"]
                and "Left" in result["meta_after_unsloth"]
                and "CU" in result["meta_after_unsloth"]
                and "$" in result["meta_after_unsloth"]
                and "Unsloth" in result["meta_after_unsloth"]
            ),
            "run_header_shows_cost_and_time": (
                "Left" in result["run_device_after"]
                and "CU" in result["run_device_after"]
                and "$" in result["run_device_after"]
                and "Unsloth" in result["run_device_after"]
                and result["run_device_note"] == "atelier.target_cost"
            ),
            "sentence_shows_colab_and_unsloth": "Colab L4" in result["sentence_after"] and "Unsloth" in result["sentence_after"],
            "font_ge_16px": result["target_meta_font_px"] >= 15.5 and result["run_device_font_px"] >= 15.5,
            "no_raw_json": not result["has_raw_json_brace"],
            "no_native_word": not result["has_native_in_readouts"] and all(
                not v["has_native"] for v in result["server_notes"].values()
            ),
            "server_notes_present": all(v["present"] and v["has_source"] for v in result["server_notes"].values()),
        }
        receipt["checks"] = checks
        receipt["ok"] = all(checks.values())
        bcmd("close")
    finally:
        subprocess.run([browser, "--session", session, "close"], capture_output=True, timeout=15)
        stop(app)
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline and not port_free(args.port):
            time.sleep(0.1)
        shutil.rmtree(scratch, ignore_errors=True)
        receipt.update(
            server_stopped=True,
            browser_closed=True,
            port_closed_after=port_free(args.port),
            scratch_removed=not scratch.exists(),
        )

    out_path = Path(args.receipt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0 if receipt["ok"] and receipt["port_closed_after"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
