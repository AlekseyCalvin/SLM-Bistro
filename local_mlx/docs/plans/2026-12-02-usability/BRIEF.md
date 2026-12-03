# Brief: make the local app usable at every size, with Talks that organize themselves and telemetry that tells the truth

Owner's verdict (2026-12-02): the app looks fine visually, but its function is a mess. At a narrow window or phone width the chat can't be found; the page shows only the TALKS and STEERING session lists. Dozens of Talks from one day fill the list, some still showing as active. The owner asked why anyone would need so many conversations. Different app instances also show different RAM readings, so at least some of them are wrong. The owner wants the Talks list to read like a compact project and session list (think of a coding agent's sidebar), with automatic, efficient archiving, and every element laid out for clarity at every size (AGENTS.md §2.11 "Usability first").

You are the implementer and your own first reviewer. Repo `/Users/SOON/Free_SLM_Bistro`, local app in `local_mlx/` (package `bistro_local`, front end in `bistro_local/web/`, env `local_mlx/.venv`).

## What happened (so you fix the cause)
On 2026-12-02, test drivers (the Colab graph/speculation matrix and the checkable-answer sets) ran against an instance using the owner's real settings folder `~/.bistro_local`. Every API request opened a new Talk: 248 of them that day in `~/.bistro_local/state.sqlite3`, table `harness_sessions` (statuses "done", "interrupted", "pending"). Titles look like `[spec_off-p0] Explain in clear, concrete terms…`, `Reply with OK.`, `Compute (47 * 38)…`.

## The experience to reach
1. **Every size.** At 375×812, 768×1024, 1280×800 and 1920×1080, at text size 1 and 1.25, the BISTRO chat is the first thing a person can reach and use: the conversation, the composer and the send button. Session lists (Talks, Steering) collapse into a drawer or toggle at narrow widths. The rail, tabs, MENU row, deck and telemetry row reflow without horizontal scroll, clipped text or overlapping controls. Tap targets are at least 44 px, and text stays at or above `.9rem` (§2.11). Check the other modules (ATELIER, SALON, SAE, MANIFOLDS, NLA, ATHANOR, MANAGER) at the same sizes and fix what breaks.
2. **Talks that organize themselves.**
   - A compact list grouped by recency (today, yesterday, this week, older) and by module, course or project where those exist.
   - Search, rename, pin, archive and unarchive, multi-select archive, and an Archive view that brings sessions back.
   - Automatic archiving, without a confirmation dialog: probe sessions are archived at creation; finished one-off sessions archive after a sensible age (choose one and explain it in the receipt and in the hover note); stale "pending" or "interrupted" statuses with no live job behind them resolve at startup instead of looking active.
   - A status marker only on sessions that are actually running.
3. **Probe sessions.** API requests can carry `"probe": true` in the body (and the header `X-Bistro-Probe: 1`). Their sessions are stored as probes and archived immediately, never shown in Talks. The Colab round (`local_mlx/docs/plans/2026-12-02-inkling-colab/`) will send this flag. Update the existing drivers under `local_mlx/tests/remote/` and `local_mlx/tests/gpu/` that call the chat API to send it too.
4. **Clean up the owner's Talks.** Archive (reversibly, not delete) the probe sessions created by test drivers on 2026-12-02 in `~/.bistro_local/state.sqlite3`. The owner's own sessions from earlier days stay as they are. Stop any app instance holding that database before writing to it, and back the database up first, beside it with a dated suffix.
5. **Telemetry that agrees with itself.**
   - `frame.telemetry` (`bistro_local/frame_rpc.py`) reports `ram_used` as system-wide used memory from `macmon.memory()` (anonymous minus purgeable, plus wired, plus compressed pages from `vm_stat`), and `app_mb` as this instance's own footprint.
   - Find out why two instances at the same moment disagree: sampling cadence and cache age in `macmon.MON`, an old bundle running older code, a psutil fallback in one of them, or the two figures being confused in the display.
   - Make system-wide figures identical across instances at the same moment and equal to Activity Monitor's "Memory Used". Label the per-instance figure as this app's, and say in the hover note exactly what each readout measures.

## Where to look first
- `bistro_local/web/js/talk_list.js`, `web/js/talk.js` (the Talks list and chat), `web/app.css` (grep `@media`), `web/js/core.js`.
- `bistro_local/harness/sessions.py`, `harness/sessions_rpc.py`, `harness/rpc.py` (`chat_send`), `bistro_local/conversation_data.py`.
- `bistro_local/frame_rpc.py` (`telemetry`), `bistro_local/macmon.py` (`memory`, `MON`).
- Existing interaction tests: `local_mlx/tests/web/run_*_interaction.py`.

## Verify by use (AGENTS.md §3.4)
Drive the real app as a person would: computer use, the in-app browser, Playwright, whatever works, without asking first. Start your instance on a port in 7863–7899 with its own `BISTRO_SETTINGS_DIR`, `BISTRO_LOCAL_ROOT` and `BISTRO_WORK_DIR` under `/private/tmp/bistro-*`. Seed it with a copy of the owner's `state.sqlite3` so you face the real mess, and work on the real file only for step 4. Take screenshots at every size above, before and after, into the round folder. Add or extend an interaction test that clicks, types, scrolls and selects at a narrow and a wide size. Report the bugs, lapses and oddities you meet along the way, including ones outside this brief.

## Working rules
- Keep the frame and fonts the owner likes (§2.11): masthead, telemetry row, tabs, MENU row, gold outlined buttons, the left rail with its symbols. Change layout and function freely; change visual identity only where a size forces it.
- Hover notes for every control you add or change, at the BISTRO tab's standard: write them in `bistro_local/notes/`, rebuild with `PYTHONDONTWRITEBYTECODE=1 local_mlx/.venv/bin/python local_mlx/packaging/build_notes.py`, and run `--check`. Another session is improving notes across the app, so touch only the notes for your own controls.
- Run the notes tests (`cd local_mlx && PYTHONPATH=. .venv/bin/python -m unittest discover -s tests/notes`) and the tests you touch. Commit small, reviewed commits staging only your own hunks; scan each staged diff for keys; never commit `hf2.txt`, `or.txt` or any key. End commit messages with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Keep progress lines in `local_mlx/docs/plans/2026-12-02-usability/LOG.md` and finish with `RECEIPT.md`: what changed and why, the alternatives weighed, how you verified by use (with the screenshots), figures with their conditions, and what stays open. The folder is gitignored: commit it with `git add -f`.
- If you disagree with part of this brief, write why in the LOG and proceed on your judgment.
