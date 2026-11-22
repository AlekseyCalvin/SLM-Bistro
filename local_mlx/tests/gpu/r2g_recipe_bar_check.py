"""R2g outside-sandbox verification: live lean server + agent-browser check of RECIPE bars & dock placement."""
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
MODULES = ("bistro", "atelier", "salon", "sae", "manifolds", "nla", "manager")
RECIPE_MODULES = {"bistro", "atelier", "sae", "manifolds", "nla"}
PORT = 7877


def ab(session: str, *args: str) -> str:
    cmd = ["agent-browser", "--session", session, *args]
    out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=30)
    return out.strip()


def ab_eval(session: str, expr: str):
    raw = ab(session, "eval", expr)
    try:
        return json.loads(raw)
    except Exception:
        return raw


def wait_server(url: str) -> None:
    for _ in range(90):
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                d = json.loads(r.read())
                if d.get("ready"):
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"Lean server did not become ready at {url}")


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="bistro-r2g-e2e-"))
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
    session = f"r2g-check-{os.getpid()}"
    shots_dir = REPO / "local_mlx" / "docs" / "plans" / "2026-11-13-review"
    shots_dir.mkdir(parents=True, exist_ok=True)
    try:
        wait_server(f"http://127.0.0.1:{PORT}/api/health")
        ab(session, "open", f"http://127.0.0.1:{PORT}/")
        ab(session, "wait", "#bar-ctx")

        for width, height in ((1440, 900), (1920, 1080)):
            ab(session, "set", "viewport", str(width), str(height))
            for mod in MODULES:
                ab_eval(
                    session,
                    f"(() => {{ const b = [...document.querySelectorAll('.nx-tab')].find(x => x.dataset.mod === '{mod}'); b?.click(); }})()",
                )
                time.sleep(0.25)
                info = ab_eval(
                    session,
                    """(() => {
                        window.dispatchEvent(new Event('resize'));
                        const bars = document.getElementById('bars');
                        const m1 = document.getElementById('bar-model')?.getBoundingClientRect();
                        const m2 = document.getElementById('bar-ctx')?.getBoundingClientRect();
                        const dock = document.getElementById('nx-dock')?.getBoundingClientRect();
                        const ctx = document.getElementById('bar-ctx');
                        const words = [...ctx.querySelectorAll('.nx-bar-word')].map(x => x.textContent.trim());
                        const btns = [...ctx.querySelectorAll('.nx-bar-grp button')].map(x => x.textContent.trim());
                        const hasBadge = !!ctx.querySelector('.nx-recipe-badge');
                        const recipeCtl = [...ctx.querySelectorAll('.nx-bar-ctl')].length;
                        return {
                            below: bars?.classList.contains('nx-info-below'),
                            m1Right: m1?.right || 0,
                            m2Right: m2?.right || 0,
                            m1Top: m1?.top || 0,
                            dockLeft: dock?.left || 0,
                            dockTop: dock?.top || 0,
                            words,
                            btns,
                            hasBadge,
                            recipeCtl,
                        };
                    })()""",
                )
                assert info["below"] is False, (width, height, mod, info)
                assert info["dockLeft"] >= max(info["m1Right"], info["m2Right"]) - 2, (width, height, mod, info)
                assert not info["hasBadge"], (width, height, mod, info)
                if mod in RECIPE_MODULES:
                    assert "Recipe" in info["words"], (width, height, mod, info)
                    assert "Choose…" in info["btns"] and "Save…" in info["btns"], (width, height, mod, info)
                    for legacy in ("Apply", "Save as…", "Save recipe"):
                        assert legacy not in info["btns"], (width, height, mod, legacy, info)
                if width == 1440 and mod in ("bistro", "sae", "atelier"):
                    ab(session, "screenshot", str(shots_dir / f"r2g-{width}-{mod}.png"))
                elif width == 1920 and mod == "bistro":
                    ab(session, "screenshot", str(shots_dir / f"r2g-{width}-{mod}.png"))
                print(f"PASS layout {width}x{height} {mod}: below={info['below']} dockLeft={info['dockLeft']:.0f}")

        # Functional test in BISTRO at 1440x900
        ab(session, "set", "viewport", "1440", "900")
        ab_eval(
            session,
            "(() => { document.querySelector('.nx-tab[data-mod=\"bistro\"]')?.click(); })()",
        )
        time.sleep(0.25)

        # Open Choose… and apply Creative writing
        ab_eval(
            session,
            """(() => {
                const grp = [...document.querySelectorAll('#bar-ctx .nx-bar-grp')].pop();
                grp.querySelector('button').click();
            })()""",
        )
        time.sleep(0.25)
        menu_items = ab_eval(
            session,
            "[...document.querySelectorAll('#layer .nx-menu2 button')].map(b => b.textContent.trim())",
        )
        assert any("Defaults" in x for x in menu_items), menu_items
        assert any("Creative writing" in x for x in menu_items), menu_items
        ab_eval(
            session,
            "[...document.querySelectorAll('#layer .nx-menu2 button')].find(b => b.textContent.includes('Creative writing')).click()",
        )
        time.sleep(0.4)

        # Save… -> Save as… custom recipe -> Save overwrite -> Delete
        ab_eval(
            session,
            """(() => {
                const grp = [...document.querySelectorAll('#bar-ctx .nx-bar-grp')].pop();
                grp.querySelectorAll('button')[1].click();
            })()""",
        )
        time.sleep(0.25)
        pop_ok = ab_eval(
            session,
            """(() => {
                const p = document.querySelector('#layer .nx-pop2');
                const bs = [...p.querySelectorAll('button')].map(b => ({ t: b.textContent.trim(), dis: b.disabled }));
                const inp = p.querySelector('input');
                inp.value = 'R2g Warm Smoke';
                p.querySelectorAll('button')[1].click();
                return bs;
            })()""",
        )
        assert pop_ok[0]["t"] == "Save" and pop_ok[0]["dis"] is True and pop_ok[1]["t"] == "Save as…", pop_ok
        time.sleep(0.35)

        # Open Save… again -> Save overwrite button should now be enabled
        ab_eval(
            session,
            """(() => {
                const grp = [...document.querySelectorAll('#bar-ctx .nx-bar-grp')].pop();
                grp.querySelectorAll('button')[1].click();
            })()""",
        )
        time.sleep(0.25)
        pop2_ok = ab_eval(
            session,
            """(() => {
                const p = document.querySelector('#layer .nx-pop2');
                const b = p.querySelector('button');
                const state = { t: b.textContent.trim(), dis: b.disabled };
                b.click();
                return state;
            })()""",
        )
        assert pop2_ok["t"] == "Save" and pop2_ok["dis"] is False, pop2_ok
        time.sleep(0.3)

        # Delete saved recipe via Choose…
        ab_eval(
            session,
            """(() => {
                const grp = [...document.querySelectorAll('#bar-ctx .nx-bar-grp')].pop();
                grp.querySelector('button').click();
            })()""",
        )
        time.sleep(0.25)
        del_found = ab_eval(
            session,
            """(() => {
                const b = [...document.querySelectorAll('#layer .nx-menu2 button')].find(x => x.textContent.includes('Delete · R2g Warm Smoke'));
                if (!b) return false;
                b.click();
                return true;
            })()""",
        )
        assert del_found is True
        time.sleep(0.25)
        print("PASS functional BISTRO Choose/Apply/Save-as/Save/Delete")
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
