# Hover documentation · P6

The nine module files are the authored source for `web/notes.json`. They explain the current kit’s controls, their interactions and selection criteria. They do not change a control’s behavior. The owner’s 2026-11-12 evening correction in the overhaul contract governs length and formatting.

## Authoring and compilation

Use `### atelier.<registry-key>` for ATELIER and `### <module>.<label-slug>` for exported controls. The slug lowercases the label, replaces each run of characters outside ASCII letters/digits with a hyphen, then trims boundary hyphens. Keep labels in sync with the live registry and builders.

Each concept has Markdown prose, a `Typical: …` line and, where applicable, `Source: …`. Use short paragraphs, bold terms, display `$$…$$` equations followed by an authored explanation of every symbol, inline `$…$` quantities, and a short practical list. Core concepts have 150–400 words. Narrow actions and individual choice entries can be shorter when the concept is already explained by their parent. Do not replace explanation with a range, field inventory or a restated label.

`#### <exact option value>` introduces an option. Use the stored value rather than a prettified label. A blank value is valid. The compiler supports three explicit reuse directives:

- `Alias: module.key` as the entire note shares the complete concept and option map. This is used when torch/MLX or several controls express the same concept.
- `Options: module.key` on a regular note shares an option map. Locally authored option entries can override individual values.
- `Note: module.key` as an option’s entire body reuses that concept’s prose, Typical and Source. The 18 training-method choices use their full authored method notes.

References must resolve; duplicate keys/options, wrong-module keys, cycles and mixed alias/reference content fail compilation. The compiler uses only the standard library and writes the JSON atomically. It preserves Markdown and TeX. No model, framework or UI host is needed.

From the workspace root:

```sh
PYTHONDONTWRITEBYTECODE=1 local_mlx/.venv/bin/python local_mlx/packaging/build_notes.py
PYTHONDONTWRITEBYTECODE=1 local_mlx/.venv/bin/python local_mlx/packaging/build_notes.py --check
PYTHONDONTWRITEBYTECODE=1 local_mlx/.venv/bin/python -m unittest discover -s local_mlx/tests/notes -v
node --check local_mlx/tests/notes/render_math.mjs
node local_mlx/tests/notes/render_math.mjs
```

The output shape stays `{key: {md, typical, source, options: {value: md}}}`. All values are strings except the option map. There is no new HTTP endpoint. P3’s `web/js/notes.js` resolves these keys and the hover renderer displays the Markdown. Display style, pinning, positioning and scroll behavior belong to P3.

## Coverage at completion, 2026-11-13

| Module | Lookup notes | Authored concepts | Aliases |
|---|---:|---:|---:|
| ATELIER | 125 | 125 | 0 |
| BISTRO | 189 | 100 | 89 |
| MANAGER | 115 | 53 | 62 |
| NLA | 71 | 28 | 43 |
| SAE | 106 | 57 | 49 |
| MANIFOLDS | 46 | 22 | 24 |
| SALON | 61 | 21 | 31 |
| ATHANOR | 41 | 41 | 0 |
| Frame | 138 | 59 | 79 |
| Total | 842 | 465 | 377 |

Counts include aliases as lookup notes, not as separately written essays. Option maps are additional and are shared where appropriate. The optimizer map covers all 149 torch metadata IDs and ten installed MLX IDs; some IDs overlap across backends. Coverage is documentation coverage, not proof that every optimizer can train through the generic loop.

The test gate checks the current method registry (103 fields, 18 methods and all choice values), current builder/JavaScript labels, labels generated from the folder-role table, and a retained exported-layout inventory. It reads the newest cached `~/.bistro_local/lean-schema-*.json` when available; set `BISTRO_NOTES_SCHEMA=/path/to/schema.json` for a specific export. It never starts or mutates the owner’s app. The retained inventory keeps conditional/MLX controls visible to CPU-only checks. Its fixed choice lists are checked too; repository IDs, machine paths and user-populated model lists use their parent concept rather than pretend per-artifact documentation.

`tests/notes/depth_requirements.json` names 166 substantive concepts with a 150–400-word gate, emphasis and practical reading lists. All remaining notes have a minimum substance gate, and every option must contain explanatory prose. These gates catch missing/thin entries; word counts cannot establish scientific correctness. The KaTeX check parses inline and display mathematics with the page’s bundled renderer, rejects unmatched delimiters, and the Python gate requires an authored legend after each display equation. `BISTRO_NOTES_KATEX` can select the renderer if the virtual environment layout changes.

## Evidence and limits

Kit-specific statements were checked against the registry, RunSpec routing, shared/MLX trainers, optimizer constructors and installed primary-library documentation, loaders, prompt builders, interpretability code, service/settings handlers and project/Recipe code. Papers and official project documentation supply the definitions and provenance linked from the notes. The 57 additional primary references are registered under the P6 group in `sources_local.py`; a test requires every external note citation to be registered there.

Values described as a starting point are tuning advice, not a measured optimum or promised speedup. Local approximations (MicroAdam, SophiaG and COSMOS), inactive arguments, loss normalization differences and backend/protocol restrictions are identified explicitly. The scheduler notes reflect the current shared preview/run factory, including zero warm-up, separate cyclic/one-cycle/restart behavior and refusal of Proportion as a scheduler.

No model was loaded or trained for P6, no dependency installed, and no runtime/Space deployed. Source inspection and constructor metadata do not verify each optimizer’s update protocol, each architecture/loss combination, numerical parity across backends, or a published recipe’s end-to-end performance. The current expanded corpus was not visually tested in the running app by P6. P3’s separate contract report records its earlier real-note rendering checks; those are not a visual test of every final note.

## Handoffs outside P6 ownership

- **P4 / registry metadata:** `struct_d` and `struct_seed` are shown for GAWS/GAWS-D although those constructors do not consume GPart’s global vector size or partition seed. Restrict applicability or label them accurately. `struct_init=none` currently draws a normal initialization rather than leaving it uninitialized. `precompute_ref` cannot unconditionally promise freeing a reference model; reference adapters can share a base. `ref_free` changes the objective and cannot promise exactly half the work. Remove the fixed “~30% slower” checkpointing claim. The new over-length `drop` policy also makes “longer rows are truncated” incomplete. Notes document actual semantics; registry `info` was not edited.
- **P1 / P4 method support:** MLX ORPO accepts `reward_scaling` but its installed trainer marks it unimplemented. The notes identify it as inactive. TRL LUSPO/VESPO require sequence-level importance ratios, while the torch registry does not currently expose that choice. Honor optimizer `supports` metadata and additional documented constructor/group requirements; a legacy list entry is not proof of runnable protocol. The notes do not advertise every listed class as trainable.
- **P1 / scientific naming:** installed MLX `ppo_trainer.py` uses judged pairs, policy-to-reference ratios and normalized policy-score-gap advantages, without a learned value network. This differs from the standard old-policy actor–critic presentation. The PPO and epsilon notes explicitly describe that formulation. Review the method’s naming/admission before presenting its results as a reproduction of standard PPO. The installed RLHF-REINFORCE objective is likewise described as that library’s scored-trajectory formulation, not a verified textbook estimator.
- **P3 / P4 note routing:** keep explicit `data-note="atelier.<field-key>"` for registry controls, and `data-note-option="<stored value>"` for choice help. New optimizer parameter controls can use `atelier.optimizer_params` and the common beta/epsilon/momentum notes, plus the exact constructor parameter documentation P2 supplies. Do not assign the universal Adam meaning to every same-named constructor keyword.
- **P7 BISTRO:** the shared prompt builder’s history value zero currently means single-turn. A future “limit off” default needs a separate convention or a behavior change; it cannot be implemented by relabelling zero as unlimited. Current history notes state the code behavior.
- **P7 MANIFOLDS:** the custom dataset `#tokens` value is a whitespace word-count proxy in the current family builder. Rename the label or compute tokenizer counts; notes disclose the proxy. Changing the label will require its matching note key.
- **P7 MANAGER:** old source labels containing the prohibited terminology remain covered by legacy keys, while the prose uses precise runtime/process/library terms. New controls, renames and new capability choices need corresponding note keys; rerun the coverage gate after the page changes. Folder preferences describe path roles, not a guarantee that pre-existing entries were moved.

The package Status in `docs/plans/2026-11-12-overhaul.md` is the completion report and command/evidence record.
