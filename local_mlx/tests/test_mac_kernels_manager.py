"""Tests for D6: Hub kernels pin, mac_kernels host safety, Triton/MLX toggles, Manager UI & notes."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

LOCAL_MLX = Path(__file__).resolve().parents[1]
REPO = LOCAL_MLX.parent
for p in (str(LOCAL_MLX), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)


class TestD6HubPinAndHostSafety(unittest.TestCase):
    def test_packs_hf_kernels_pin_range(self):
        from bistro_local import packs

        spec = packs.BY_ID["hf-kernels"]
        self.assertEqual(spec["requires"], ["kernels>=0.19.0,<0.21.0"])
        self.assertIn("kernel:hugging-face", spec["provides"])

        judged = packs.judge(
            {"kernels": {"was": None, "now": "0.19.0"}},
            {},
            True,
        )
        self.assertEqual(judged["verdict"], "ok")

    def test_mac_kernels_imports_no_torch_or_mlx(self):
        code = (
            "import sys; sys.path.insert(0, %r); "
            "from bistro_local.kernels import mac_kernels; "
            "inv = mac_kernels.inventory({}); "
            "assert 'torch' not in sys.modules, 'torch leaked into host'; "
            "assert 'mlx' not in sys.modules, 'mlx leaked into host'; "
            "assert 'triton' not in sys.modules, 'triton leaked into host'; "
            "assert any(row['id'] == 'metal-flash-attention' for row in inv['rows']); "
            "print('HOST_SAFE_OK')"
        ) % (str(LOCAL_MLX),)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("HOST_SAFE_OK", proc.stdout)

    def test_mac_kernels_inventory_avoids_native_word(self):
        from bistro_local.kernels import mac_kernels

        inv = mac_kernels.inventory({})
        texts = [inv["summary"]]
        for r in inv["rows"]:
            texts.extend([r["name"], r["version"], r["status"], r["detail"]])
        for t in texts:
            self.assertNotRegex(t, r"\bnative(?:ly)?\b", f"Forbidden word in {t!r}")


class TestD6RuntimeTogglesAndPersistence(unittest.TestCase):
    def test_triton_apple_toggle_and_cpu_fallback_parity(self):
        import torch
        from bistro_local.kernels import triton_apple

        orig = triton_apple.is_enabled()
        self.addCleanup(triton_apple.set_enabled, orig)

        triton_apple.set_enabled(False)
        st = triton_apple.status()
        self.assertFalse(st["enabled"])
        self.assertEqual(st["active_backend"], "disabled")
        self.assertFalse(triton_apple.is_available())

        x = torch.tensor([[1.0, -2.0, 3.0, 0.5]])
        w = torch.tensor([1.0, 0.5, 2.0, 1.5])
        y = triton_apple.rms_norm(x, w, eps=1e-6)
        ref = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
        self.assertTrue(torch.allclose(y, ref, atol=1e-5))

        triton_apple.set_enabled(True)
        st_on = triton_apple.status()
        self.assertTrue(st_on["enabled"])
        self.assertNotEqual(st_on["active_backend"], "disabled")

    def test_mlx_fast_master_and_part_toggles_preserve_preferences(self):
        from bistro_local import mlx_fast
        from bistro_local.kernels import mac_kernels

        self.assertFalse(mac_kernels.TOGGLE_DEFAULTS["mlx_fast_gqa"])
        self.assertFalse(mac_kernels.TOGGLE_DEFAULTS["mlx_fast_norm"])
        orig_status = dict(mlx_fast.status()["defaults"])
        self.addCleanup(
            lambda: [mlx_fast.set_enabled(p, orig_status[p]) for p in mlx_fast.PARTS]
        )

        # Turn master off while keeping per-part qmm=True, norm=False
        prefs = {
            "mac_triton_enabled": True,
            "mlx_fast_enabled": False,
            "mlx_fast_qmm": True,
            "mlx_fast_gqa": True,
            "mlx_fast_norm": False,
            "mlx_fast_mtp": True,
            "mlx_fast_chain": True,
        }
        mac_kernels.apply_settings(prefs)
        live = mlx_fast.status()["defaults"]
        self.assertTrue(all(not v for v in live.values()))

        inv = mac_kernels.inventory(prefs, {"mlx_fast": mlx_fast.status()})
        qmm_row = next(r for r in inv["rows"] if r["id"] == "mlx-fast-qmm")
        norm_row = next(r for r in inv["rows"] if r["id"] == "mlx-fast-norm")
        self.assertTrue(qmm_row["enabled"])
        self.assertEqual(qmm_row["status"], "Off (master off)")
        self.assertFalse(norm_row["enabled"])

        # Re-enabling master restores saved preferences (norm stays False, rest True)
        prefs_on = dict(prefs, mlx_fast_enabled=True)
        mac_kernels.apply_settings(prefs_on)
        live_on = mlx_fast.status()["defaults"]
        self.assertTrue(live_on["qmm"])
        self.assertTrue(live_on["gqa"])
        self.assertFalse(live_on["norm"])
        self.assertTrue(live_on["mtp"])
        self.assertTrue(live_on["chain"])

    def test_module_settings_persists_kernel_toggles(self):
        from bistro_local import mlx_fast, paths
        from bistro_local.ui import module_settings

        tmp = Path(tempfile.mkdtemp(prefix="bistro-d6-ms-", dir="/private/tmp"))
        self.addCleanup(shutil.rmtree, tmp, True)
        orig_enabled = dict(mlx_fast.status()["defaults"])
        self.addCleanup(
            lambda: [mlx_fast.set_enabled(p, orig_enabled[p]) for p in mlx_fast.PARTS]
        )
        orig_last = module_settings._LAST_APPLIED
        self.addCleanup(setattr, module_settings, "_LAST_APPLIED", orig_last)

        def fake_worker(cmd):
            if cmd == "apply":
                module_settings.apply_runtime_settings()
            return module_settings.runtime_stats()

        with (
            patch.object(paths, "SETTINGS_DIR", tmp),
            patch.object(paths, "SETTINGS_FILE", tmp / "settings.json"),
            patch.object(paths, "ROOT", tmp / "root"),
            patch.object(module_settings, "worker_command", side_effect=fake_worker),
            patch.object(module_settings, "allocated", return_value=0),
        ):
            (tmp / "root").mkdir(parents=True, exist_ok=True)
            module_settings._LAST_APPLIED = None
            res = module_settings.api_modules(
                {},
                {
                    "set": {
                        "mac_triton_enabled": False,
                        "mlx_fast_enabled": True,
                        "mlx_fast_qmm": False,
                        "mlx_fast_gqa": True,
                    }
                },
            )
            saved = json.loads((tmp / "settings.json").read_text())
            self.assertFalse(saved["mac_triton_enabled"])
            self.assertTrue(saved["mlx_fast_enabled"])
            self.assertFalse(saved["mlx_fast_qmm"])
            self.assertTrue(saved["mlx_fast_gqa"])
            self.assertFalse(mlx_fast.enabled("qmm"))
            self.assertTrue(mlx_fast.enabled("gqa"))
            self.assertIn("kernels", res)
            triton_row = next(r for r in res["kernels"]["rows"] if r["id"] == "macos-triton")
            self.assertEqual(triton_row["status"], "Disabled · fallback path")


class TestD6ManagerUIAndNotes(unittest.TestCase):
    KERNEL_NOTE_KEYS = (
        "manager.kernels",
        "manager.macos-triton-build",
        "manager.mlx-kernels",
        "manager.verify-quantized-matmul",
        "manager.packed-gqa-verify-attention",
        "manager.fused-add-and-rmsnorm",
        "manager.checkpoint-mtp-drafting",
        "manager.device-draft-chains",
        "manager.dory-ngpt-mlx-kernels",
        "manager.metal-flash-sdpa-bridge",
        "manager.hugging-face-kernels-pack",
        "manager.refresh-kernels",
        "manager.open-components",
        "manager.kernel-settings",
    )

    def test_notes_json_and_r4_rules_cover_all_kernel_controls(self):
        notes_tests = str(LOCAL_MLX / "tests" / "notes")
        if notes_tests not in sys.path:
            sys.path.insert(0, notes_tests)
        import test_coverage as tc

        notes = json.loads((LOCAL_MLX / "bistro_local" / "web" / "notes.json").read_text())
        for key in self.KERNEL_NOTE_KEYS:
            self.assertIn(key, notes, f"Missing hover note {key}")
            tc.validate_r4_note(self, key, notes[key], is_depth=False)
            combined = " ".join(str(v) for v in notes[key].values())
            self.assertNotRegex(combined, r"\bnative(?:ly)?\b", key)

    def test_manager_and_modules_js_syntax_and_ui_rules(self):
        modules_js = LOCAL_MLX / "bistro_local" / "web" / "js" / "modules.js"
        manager_js = LOCAL_MLX / "bistro_local" / "web" / "js" / "modules" / "manager.js"
        for js_path in (modules_js, manager_js):
            proc = subprocess.run(["node", "--check", str(js_path)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)

        mgr_src = manager_js.read_text()
        kernels_part = mgr_src[mgr_src.index("export function kernelsPanel") :]
        self.assertNotIn("JSON.stringify", kernels_part)
        self.assertNotRegex(kernels_part, r"\bnative(?:ly)?\b")
        notes = json.loads((LOCAL_MLX / "bistro_local" / "web" / "notes.json").read_text())
        for key in re.findall(r"'(manager\.[a-z0-9-]+)'", mgr_src):
            self.assertIn(key, notes, f"UI data-note {key} missing from notes.json")

    def test_lean_server_route_roundtrip_and_page_cookie(self):
        from bistro_local import mlx_fast, paths
        from bistro_local.lean import server
        from bistro_local.ui import module_settings

        tmp = Path(tempfile.mkdtemp(prefix="bistro-d6-srv-", dir="/private/tmp"))
        self.addCleanup(shutil.rmtree, tmp, True)
        orig_enabled = dict(mlx_fast.status()["defaults"])
        self.addCleanup(
            lambda: [mlx_fast.set_enabled(p, orig_enabled[p]) for p in mlx_fast.PARTS]
        )
        orig_last = module_settings._LAST_APPLIED
        self.addCleanup(setattr, module_settings, "_LAST_APPLIED", orig_last)
        orig_ready = server.STATE["ready"]
        self.addCleanup(server.STATE.__setitem__, "ready", orig_ready)

        class _BufWriter:
            def __init__(self):
                self.buf = bytearray()

            def write(self, data: bytes):
                self.buf.extend(data)

            async def drain(self):
                return None

        async def dispatch(method: str, target: str, headers: dict, body: bytes = b"") -> tuple[int, dict, bytes]:
            w = _BufWriter()
            req = server.Request(method, target, {k.lower(): v for k, v in headers.items()}, body)
            await server.route(req, w)
            raw = bytes(w.buf)
            head_raw, _, payload = raw.partition(b"\r\n\r\n")
            lines = head_raw.decode("latin-1").split("\r\n")
            status = int(lines[0].split(" ", 2)[1])
            hdrs = {}
            for line in lines[1:]:
                k, _, v = line.partition(":")
                hdrs[k.strip().lower()] = v.strip()
            return status, hdrs, payload

        def fake_worker(cmd):
            if cmd == "apply":
                module_settings.apply_runtime_settings()
            return module_settings.runtime_stats()

        with (
            patch.object(paths, "SETTINGS_DIR", tmp),
            patch.object(paths, "SETTINGS_FILE", tmp / "settings.json"),
            patch.object(paths, "ROOT", tmp / "root"),
            patch.object(module_settings, "worker_command", side_effect=fake_worker),
            patch.object(module_settings, "allocated", return_value=0),
        ):
            (tmp / "root").mkdir(parents=True, exist_ok=True)
            module_settings._LAST_APPLIED = None
            module_settings.install_routes(server)
            server.STATE["ready"] = True

            async def exercise():
                base_hdr = {"Host": f"127.0.0.1:{server.PORT}", "Origin": f"http://127.0.0.1:{server.PORT}"}
                st_home, h_home, html = await dispatch("GET", "/", base_hdr)
                self.assertEqual(st_home, 200)
                cookie = h_home.get("set-cookie", "").split(";", 1)[0]
                self.assertTrue(cookie.startswith("bistro_page="))
                self.assertIn(b"/web/js/app.js", html)
                self.assertIn(b"/web/modules.css", html)

                st_nock, _, _ = await dispatch("POST", "/api/modules", base_hdr, b"{}")
                self.assertEqual(st_nock, 403)

                for asset, needle in (
                    ("/web/js/modules.js", b"kernelsPanel"),
                    ("/web/js/modules/manager.js", b"mac_triton_enabled"),
                    ("/web/notes.json", b"manager.macos-triton-build"),
                    ("/api/packs/status", b"kernels>=0.19.0,<0.21.0"),
                ):
                    st_a, _, body_a = await dispatch("GET", asset, base_hdr)
                    self.assertEqual(st_a, 200, asset)
                    self.assertIn(needle, body_a, asset)

                auth_hdr = {**base_hdr, "Cookie": cookie}
                st_m0, _, b_m0 = await dispatch("POST", "/api/modules", auth_hdr, b"{}")
                self.assertEqual(st_m0, 200)
                m0 = json.loads(b_m0.decode())
                self.assertEqual(
                    {row["id"] for row in m0["kernels"]["rows"]},
                    {"macos-triton", "mlx-fast-qmm", "mlx-fast-gqa", "mlx-fast-norm", "mlx-fast-mtp",
                     "mlx-fast-chain", "dory-ngpt-mlx", "metal-flash-sdpa", "metal-flash-attention", "hf-kernels-pack"},
                )
                self.assertFalse(m0["kernels"]["toggles"]["mlx_fast_gqa"])

                st_m1, _, b_m1 = await dispatch(
                    "POST",
                    "/api/modules",
                    auth_hdr,
                    json.dumps({"set": {"mac_triton_enabled": False, "mlx_fast_gqa": True}}).encode(),
                )
                self.assertEqual(st_m1, 200)
                m1 = json.loads(b_m1.decode())
                self.assertFalse(m1["kernels"]["toggles"]["mac_triton_enabled"])
                self.assertTrue(m1["kernels"]["toggles"]["mlx_fast_gqa"])

                st_m2, _, b_m2 = await dispatch("POST", "/api/modules", auth_hdr, b"{}")
                self.assertEqual(st_m2, 200)
                m2 = json.loads(b_m2.decode())
                self.assertFalse(m2["kernels"]["toggles"]["mac_triton_enabled"])
                self.assertTrue(m2["kernels"]["toggles"]["mlx_fast_gqa"])

            asyncio.run(exercise())

    def test_node_kernels_panel_dom_and_toggle_interaction(self):
        from bistro_local.kernels import mac_kernels

        inv0 = mac_kernels.inventory({})
        inv1 = mac_kernels.inventory({"mac_triton_enabled": False, "mlx_fast_gqa": True})
        payload0 = json.dumps({"values": inv0["toggles"], "kernels": inv0})
        payload1 = json.dumps({"values": inv1["toggles"], "kernels": inv1})
        manager_js = LOCAL_MLX / "bistro_local" / "web" / "js" / "modules" / "manager.js"
        notes_json = LOCAL_MLX / "bistro_local" / "web" / "notes.json"

        node_script = """
import { registerHooks } from 'node:module';
import fs from 'node:fs';
import assert from 'node:assert/strict';

const payload0 = %s;
const payload1 = %s;
const notes = JSON.parse(fs.readFileSync(%r, 'utf8'));
const posts = [];

class El {
  constructor(tag) {
    this.tagName = tag.toUpperCase();
    this.attrs = {};
    const cls = new Set();
    this.classList = {
      _s: cls,
      add: (...c) => c.forEach(x => cls.add(x)),
    };
    this.children = [];
    this.style = {};
    this.checked = false;
    this.disabled = false;
    this._text = '';
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  hasAttribute(k) { return k in this.attrs; }
  append(...items) {
    for (const it of items.flat(Infinity)) {
      if (it == null || it === false) continue;
      this.children.push(typeof it === 'object' ? it : String(it));
    }
  }
  replaceChildren(...items) { this.children = []; this.append(...items); }
  set textContent(v) { this._text = String(v); this.children = [this._text]; }
  get textContent() { return this.children.map(c => typeof c === 'string' ? c : c.textContent).join(''); }
  queryAll(pred, out = []) {
    if (pred(this)) out.push(this);
    for (const c of this.children) if (c instanceof El) c.queryAll(pred, out);
    return out;
  }
}

const mkH = (tag, props, ...kids) => {
  const el = new El(tag);
  if (props) for (const [k, v] of Object.entries(props)) {
    if (k === 'class') String(v).split(/\\s+/).filter(Boolean).forEach(x => el.classList.add(x));
    else if (k === 'checked') el.checked = Boolean(v);
    else if (k.startsWith('on')) el[k] = v;
    else if (v != null) el.setAttribute(k, v);
  }
  el.append(...kids);
  return el;
};

registerHooks({
  resolve(specifier, context, nextResolve) {
    if (specifier === './common.js' || specifier === '../core.js' || specifier === '../ui.js' || specifier === '../rpc.js') {
      return { url: 'mock:' + specifier.replace(/[.\\/]/g, '_'), shortCircuit: true };
    }
    return nextResolve(specifier, context);
  },
  load(url, context, nextLoad) {
    if (url === 'mock:__common_js') {
      return {
        format: 'module',
        shortCircuit: true,
        source: `
          export const h = globalThis.__H;
          export const request = globalThis.__REQ;
          export const error = e => { throw e; };
          export const bytes = n => String(n);
          export const table = (headers, rows) => h('table', { class: 'p7-table' },
            h('thead', null, h('tr', null, headers.map(x => h('th', null, x)))),
            h('tbody', null, rows.map(cells => h('tr', null, cells.map(x => h('td', null, x)))))
          );
          export const field = (label, input, note, key) => h('div', { class: 'p7-field' },
            h('span', { class: 'f-n has-info', 'data-tipmd': note || '', 'data-note': key || '' }, label),
            input
          );
          export const select = () => h('select', {});
          export const toast = () => {};
        `,
      };
    }
    if (url === 'mock:___core_js') return { format: 'module', shortCircuit: true, source: 'export const S = { comps: {} }; export const set = () => {}; export const prop = () => "";' };
    if (url === 'mock:___ui_js') return { format: 'module', shortCircuit: true, source: 'export const UI = { go: () => {} }; export const toast = () => {}; export const openDialog = () => {};' };
    if (url === 'mock:___rpc_js') return { format: 'module', shortCircuit: true, source: 'export const rpc = async () => ({});' };
    return nextLoad(url, context);
  },
});

globalThis.__H = mkH;
globalThis.__REQ = async (_path, body) => {
  posts.push(body);
  if (body && body.set && body.set.mac_triton_enabled === false) return payload1;
  return payload0;
};

const mod = await import(%r);
const host = mkH('div', null);
const sc = { add: () => {} };
mod.kernelsPanel(host, sc);
await new Promise(r => setTimeout(r, 30));

const ths = host.queryAll(e => e.tagName === 'TH').map(e => e.textContent);
assert.deepEqual(ths, ['Kernel', 'Version', 'Status', 'Detail', 'Toggle']);
const trs = host.queryAll(e => e.tagName === 'TR');
assert.equal(trs.length, 1 + payload0.kernels.rows.length);
const noteEls = host.queryAll(e => 'data-note' in e.attrs && e.attrs['data-note']);
assert.ok(noteEls.length >= 11);
for (const ne of noteEls) assert.ok(ne.attrs['data-note'] in notes, 'Missing note ' + ne.attrs['data-note']);
const txt = host.textContent;
assert.ok(!/\\bnative\\b/i.test(txt), 'Found forbidden word in DOM text');
assert.ok(!txt.includes('{"'), 'Found raw JSON object in DOM text');

const checkboxes = host.queryAll(e => e.tagName === 'INPUT' && e.attrs.type === 'checkbox');
assert.equal(checkboxes.length, 7); // 2 master + 5 sub-parts
const tritonBox = checkboxes[0];
assert.equal(tritonBox.checked, true);
tritonBox.checked = false;
await tritonBox.onchange();
assert.deepEqual(posts.at(-1), { set: { mac_triton_enabled: false } });
const checkboxesAfter = host.queryAll(e => e.tagName === 'INPUT' && e.attrs.type === 'checkbox');
assert.equal(checkboxesAfter[0].checked, false);
assert.ok(host.textContent.includes('Disabled · fallback path'));
console.log('NODE_DOM_OK rows=' + (trs.length - 1) + ' checkboxes=' + checkboxes.length);
""" % (payload0, payload1, str(notes_json), manager_js.as_uri())

        proc = subprocess.run(
            ["node", "--input-type=module", "-e", node_script],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
        self.assertIn(f"NODE_DOM_OK rows={len(inv0['rows'])} checkboxes=7", proc.stdout)


if __name__ == "__main__":
    unittest.main()
