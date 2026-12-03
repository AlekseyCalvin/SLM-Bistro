"""Documentation gates: live registry + exported labels + current source builders + R4 note contract.

No model or GPU is loaded. BISTRO_NOTES_SCHEMA may name a fresh lean-schema JSON.
The checked-in inventory preserves MLX and conditional controls even on CPU-only CI.
"""
from __future__ import annotations
import ast
import importlib.util
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

_TEST_TMP = Path(tempfile.gettempdir()) / 'bistro_test_notes'
os.environ.setdefault('BISTRO_LOCAL_ROOT', str(_TEST_TMP / 'root'))
os.environ.setdefault('BISTRO_SETTINGS_DIR', str(_TEST_TMP / 'settings'))
os.environ.setdefault('BISTRO_FAST_DIR', str(_TEST_TMP / 'fast'))

LOCAL = Path(__file__).resolve().parents[2]
REPO = LOCAL.parent
sys.path.insert(0, str(LOCAL))
spec = importlib.util.spec_from_file_location('p6_build_notes', LOCAL / 'packaging' / 'build_notes.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)

_SLOPTRIM_PATH = Path.home() / '.gemini' / 'config' / 'skills' / 'sloptrim' / 'scripts' / 'detect.py'
if _SLOPTRIM_PATH.exists():
    _slop_spec = importlib.util.spec_from_file_location('sloptrim_detect', _SLOPTRIM_PATH)
    sloptrim_detect = importlib.util.module_from_spec(_slop_spec)
    _slop_spec.loader.exec_module(sloptrim_detect)
else:
    sloptrim_detect = None

# These are current source builders, not a second manually counted component list.
SOURCES = {
 'bistro': ['bistro/ui/bistro_tab.py', 'bistro/ui/steer_panel.py', *['local_mlx/bistro_local/ui/' + f for f in
    ('bistro_controls.py', 'mlx_panel.py', 'llama_panel.py', 'tools_panel.py', 'guided_panel.py', 'retrieval_panel.py')]],
 'sae': ['bistro/ui/sae_tab.py'],
 'manifolds': ['bistro/ui/manifold_tab.py'],
 'nla': ['bistro/ui/nla_tab.py', 'bistro/ui/oracle_panel.py'],
 'manager': ['local_mlx/bistro_local/ui/' + f for f in
    ('settings_tab.py', 'storage_tab.py', 'server_tab.py', 'extensions_tab.py')],
 'frame': ['local_mlx/bistro_local/ui/' + f for f in
    ('chrome.py', 'frame.py', 'course_ui.py', 'discovery_tab.py', 'workspace_ui.py', 'monitor_tab.py')],
}
SKIP = {'html', 'markdown', 'state', 'timer', 'row', 'column', 'group', 'tabs', 'tabitem', 'accordion', 'form'}
# These lists contain user/machine-specific artifact IDs or paths, not method choices.
DYNAMIC_CHOICES = {
    'bistro.draft-model-or-drafter-repo', 'bistro.mlx-draft-model',
    'manager.move-selected-hub-repos-to', 'manager.import-existing-mcp-config',
    'manager.root-folder', 'frame.menu',
}
R4A_MODULES = {'atelier', 'frame', 'manager'}
# Optional samplers are drawn from the engine registry by web/js/bistro.js (CHAIN), not by a
# Gradio builder. Their hover key is bistro.<slug(registry label)>; enforce it here so a label
# rename cannot silently drop the note back to the registry's one-line inline tip.
OPTIONAL_SAMPLER_KEYS = {'top_a', 'tfs', 'epsilon_cutoff', 'eta_cutoff', 'dynatemp_range',
                         'dynatemp_exponent', 'smoothing_factor', 'smoothing_curve'}


def optional_sampler_note_keys():
    """Read dial labels from engine/settings.py as data; no framework import."""
    tree = ast.parse((REPO / 'local_mlx/bistro_local/engine/settings.py').read_text())
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id in OPTIONAL_SAMPLER_KEYS:
            call = node.value
            if isinstance(call, ast.Call) and call.args and isinstance(call.args[0], ast.Constant):
                out[node.target.id] = 'bistro.' + builder.slug(call.args[0].value)
    return out


def word_count(text):
    # URL text is provenance, not explanatory prose.
    text = re.sub(r'\]\([^)]*\)', ']', text)
    return len(re.findall(r"\b[\w’'-]+\b", text))


def sloptrim_hits(text: str) -> list[str]:
    if sloptrim_detect is None:
        return []
    scan = sloptrim_detect.scan(text, 'prose')
    return [k for k in scan if k != '_metrics']


def validate_r4_note(testcase: unittest.TestCase, key: str, row: dict, *, is_depth: bool = False):
    testcase.assertEqual(set(row), {'core', 'md', 'typical', 'source', 'options'}, key)
    core = row['core'].strip()
    md = row['md'].strip()
    testcase.assertTrue(core, f'Note {key} has no core paragraph')
    testcase.assertLessEqual(word_count(core), 35, f'Note {key} core exceeds 35 words ({word_count(core)})')
    testcase.assertTrue(row['source'].strip(), f'Note {key} has no Source')
    min_md = 150 if is_depth else 40
    testcase.assertGreaterEqual(word_count(md), min_md, f'Note {key} md has {word_count(md)} words (min {min_md})')
    testcase.assertLessEqual(word_count(md), 220, f'Note {key} md exceeds 220 words ({word_count(md)})')
    hits = sloptrim_hits(f'{core}\n\n{md}')
    testcase.assertEqual(hits, [], f'Note {key} has sloptrim hits: {hits}')


def choices(value, named):
    if isinstance(value, str):
        if value not in named:
            raise AssertionError('unresolved choice list ' + value)
        return choices(named[value], named)
    if isinstance(value, dict):
        return {v for child in value.values() for v in choices(child, named)}
    return {str(x[1] if isinstance(x, (list, tuple)) else x) for x in value or []}


def schema_controls(schema):
    """Read the actual lean page's placement lists, including stage/composer/globals."""
    rows = {}
    def numbers(x):
        if isinstance(x, int):
            yield x
        elif isinstance(x, list):
            for v in x:
                yield from numbers(v)
    placement = {'items', 'outputs', 'stage', 'bar', 'advice', 'primary', 'composer', 'ids', 'model', 'course', 'loose'}
    def ids(x):
        if isinstance(x, list):
            for child in x:
                yield from ids(child)
        elif isinstance(x, dict):
            for k, child in x.items():
                if k in placement:
                    yield from numbers(child)
                elif isinstance(child, (list, dict)):
                    yield from ids(child)
    def add(module, i):
        c = schema['comps'].get(str(i), {})
        p, typ = c.get('p', {}), c.get('t')
        label = p.get('label') or (p.get('value') if typ == 'button' else '')
        if typ in SKIP or not isinstance(label, str) or not label.strip():
            return
        if 'nx-pk-go' in (p.get('elem_classes') or []):
            return
        # Unlabelled hidden transport boxes are excluded above, but conditional labelled controls are kept.
        key = module + '.' + builder.slug(label)
        rows[key] = label
    for module in schema['modules']:
        if module['key'] == 'atelier':  # superseded by its live method registry
            continue
        for i in set(ids(module)):
            add(module['key'], i)
    for i in set(ids(schema['globals'])):
        add('frame', i)
    return rows


def source_labels():
    out = {}
    for module, files in SOURCES.items():
        for file in files:
            tree = ast.parse((REPO / file).read_text())
            for call in (n for n in ast.walk(tree) if isinstance(n, ast.Call)):
                labels = [k.value.value for k in call.keywords if k.arg == 'label' and
                          isinstance(k.value, ast.Constant) and isinstance(k.value.value, str)]
                if isinstance(call.func, ast.Attribute) and call.func.attr == 'Button' and call.args and isinstance(call.args[0], ast.Constant):
                    labels.append(call.args[0].value)
                for label in labels:
                    if not isinstance(label, str) or not label.strip() or label in ('📁',):
                        continue
                    out[module + '.' + builder.slug(label)] = (label, file)
    # Storage controls are built from this data table, so their labels are not
    # string literals at the gradio constructor itself. Do not import paths.py:
    # importing it creates managed folders as an application startup side effect.
    path_source = REPO / 'local_mlx/bistro_local/paths.py'
    for node in ast.parse(path_source.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'FOLDERS' for t in node.targets):
            for label in ast.literal_eval(node.value).values():
                out['manager.' + builder.slug(label)] = (label, str(path_source.relative_to(REPO)))
    # SALON and Components use fieldSet rather than Gradio. Include editor/row fields too.
    for module, name in [('salon', 'salon.js'), ('manager', 'components.js')]:
        text = (LOCAL / 'bistro_local/web/js' / name).read_text()
        for label in re.findall(r"\bkey:\s*'[^']+'\s*,\s*label:\s*'([^']+)'", text):
            out[module + '.' + builder.slug(label)] = (label, name)
    return out


class Coverage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notes = builder.compile_notes()
        cls.depth_keys = set(json.loads((Path(__file__).parent / 'depth_requirements.json').read_text()))
        from bistro_local.train import methods
        cls.catalog = methods.catalog()

    def active_r4_modules(self) -> set[str]:
        env_mods = os.environ.get('BISTRO_NOTES_R4_MODULES')
        if env_mods:
            return set(builder.MODULES) if env_mods == 'all' else {m.strip() for m in env_mods.split(',') if m.strip()}
        active = set(R4A_MODULES)
        for mod in builder.MODULES:
            mod_rows = [v for k, v in self.notes.items() if k.startswith(mod + '.')]
            if mod_rows and all(
                bool(v['core'].strip()) and word_count(v['core']) <= 35 and bool(v['source'].strip()) and '\n- ' not in v['md']
                for v in mod_rows
            ):
                active.add(mod)
        return active

    def test_every_registry_field_and_choice(self):
        for f in self.catalog['fields']:
            key = 'atelier.' + f['key']
            with self.subTest(key=key):
                self.assertIn(key, self.notes)
                self.assertFalse(choices(f.get('choices'), self.catalog['named']) - set(self.notes[key]['options']), key)
        self.assertEqual(set(m['id'] for m in self.catalog['methods']) - set(self.notes['atelier.method']['options']), set())
        print(f'PASS {len(self.catalog["fields"])} registry fields and {len(self.catalog["methods"])} methods covered, including every registry choice')

    def test_current_optimizer_metadata_ids(self):
        from bistro_local.train.optimizers import metadata
        for fw in ('torch', 'mlx'):
            rows = metadata(fw)  # CPU worker / AST inspection; no model or Metal import.
            required = {r['id'] for r in rows}
            self.assertTrue(required, fw)
            self.assertEqual(required - set(self.notes['atelier.optimizer']['options']), set(), fw)
            print(f'PASS {len(required)} {fw} optimizer metadata IDs documented')

    def test_exported_fixed_choice_options(self):
        controls = json.loads((Path(__file__).parent / 'layout_inventory.json').read_text())['controls']
        checked = 0
        for key, control in controls.items():
            if key in DYNAMIC_CHOICES:
                continue
            required = choices(control.get('choices'), {})
            with self.subTest(key=key):
                self.assertEqual(required - set(self.notes[key]['options']), set())
            checked += len(required)
        print(f'PASS {checked} exported fixed choice values documented')

    def test_exported_control_labels(self):
        inventory = json.loads((Path(__file__).parent / 'layout_inventory.json').read_text())
        required = {k: v['label'] for k, v in inventory['controls'].items()}
        # Read current cached exported layouts when available; never start or mutate the owner's app.
        explicit = os.environ.get('BISTRO_NOTES_SCHEMA')
        if explicit:
            candidates = [Path(explicit)]
        else:
            candidates = sorted((Path.home() / '.bistro_local').glob('lean-schema-*.json'), key=lambda p: p.stat().st_mtime)[-1:]
        for path in candidates:
            required.update(schema_controls(json.loads(path.read_text())))
        missing = {k: lab for k, lab in required.items() if k not in self.notes}
        self.assertEqual(missing, {}, 'Missing exported control documentation')
        print(f'PASS {len(required)} exported control-label keys covered')

    def test_current_source_labels(self):
        required = source_labels()
        missing = {k: v for k, v in required.items() if k not in self.notes}
        self.assertEqual(missing, {}, 'Missing current builder/JS field documentation')
        print(f'PASS {len(required)} current source-label keys covered')

    def test_optional_sampler_notes(self):
        keys = optional_sampler_note_keys()
        self.assertEqual(set(keys), OPTIONAL_SAMPLER_KEYS, 'engine sampler labels changed')
        missing = {k: v for k, v in keys.items() if v not in self.notes}
        self.assertEqual(missing, {}, 'Missing optional-sampler hover notes')
        print(f'PASS {len(keys)} optional-sampler hover keys covered')

    def test_notes_have_substance(self):
        for key, row in self.notes.items():
            with self.subTest(key=key):
                self.assertEqual(set(row), {'core', 'md', 'typical', 'source', 'options'})
                self.assertTrue(row['core'].strip(), key)
                full_md = (row['core'] + '\n\n' + row['md']).strip()
                self.assertGreaterEqual(word_count(full_md), 50, key)
                self.assertLessEqual(word_count(full_md), 400, key)
                self.assertTrue(row['typical'].strip(), key)
                self.assertNotRegex(full_md, r'(?i)\b(native|natively|TODO|TBD|lorem ipsum)\b')
                self.assertNotRegex(full_md, r'^#{1,6}\s')
                prose_no_code = re.sub(r'`[^`]*`', '', full_md)
                self.assertEqual(prose_no_code.count('$') % 2, 0, 'unbalanced math delimiters: ' + key)
                for value, md in row['options'].items():
                    self.assertGreaterEqual(word_count(md), 12, key + ' / ' + value)

    def test_r4_notes_contract(self):
        active_mods = self.active_r4_modules()
        checked = 0
        for key, row in self.notes.items():
            mod = key.split('.', 1)[0]
            if mod not in active_mods:
                continue
            with self.subTest(key=key):
                validate_r4_note(self, key, row, is_depth=(key in self.depth_keys))
            checked += 1
        print(f'PASS {checked} R4 notes across {sorted(active_mods)} passed core<=35w, md bounds, Source, and sloptrim gates')

    def test_core_concepts_have_lecture_depth_and_reading_format(self):
        active_mods = self.active_r4_modules()
        for key in self.depth_keys:
            with self.subTest(key=key):
                row = self.notes[key]
                full_md = (row['core'] + '\n\n' + row['md']).strip()
                self.assertGreaterEqual(word_count(full_md), 150, key)
                self.assertLessEqual(word_count(full_md), 400, key)
                self.assertFalse(full_md.startswith('- '), 'Keep a prose introduction: ' + key)
                if key.split('.', 1)[0] in active_mods:
                    self.assertGreaterEqual(word_count(row['md']), 150, key)
                    self.assertLessEqual(word_count(row['md']), 220, key)
        print(f'PASS {len(self.depth_keys)} core concepts have lecture depth')

    def test_display_math_has_an_authored_symbol_legend(self):
        checked = set()
        for key, row in self.notes.items():
            for md in [row['core'] + '\n\n' + row['md'], *row['options'].values()]:
                if md in checked:
                    continue
                checked.add(md)
                for match in re.finditer(r'\$\$[\s\S]+?\$\$', md):
                    with self.subTest(key=key, formula=match[0]):
                        self.assertRegex(md[match.end():], r'^\s*Here (?:\*\*|\$)')

    def test_method_options_reuse_the_authored_concept(self):
        for method in self.catalog['methods']:
            concept = self.notes['atelier.method-' + method['id']]
            expected = f"{concept['core']}\n\n{concept['md']}".strip() if concept['md'] else concept['core']
            self.assertTrue(self.notes['atelier.method']['options'][method['id']].startswith(expected))

    def test_json_is_current_and_deterministic(self):
        built = json.loads(builder.OUTPUT.read_text())
        self.assertEqual(built, self.notes)
        self.assertEqual(self.notes, builder.compile_notes())

    def test_all_external_citations_in_local_source_registry(self):
        tree = ast.parse((LOCAL / 'bistro_local/sources_local.py').read_text())
        # Expand AX/GH/HF string constants in a restricted pure-data execution.
        body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
        env = {'AX': 'https://arxiv.org/abs/', 'GH': 'https://github.com/', 'HF': 'https://huggingface.co/'}
        exec(compile(ast.Module(body=body, type_ignores=[]), 'sources_local.py', 'exec'), env)
        registered = {url.rstrip('/') for _, rows in env['LOCAL_SOURCES'] for _, _, url in rows if url}
        tree2 = ast.parse((REPO / 'bistro/sources.py').read_text())
        body2 = [n for n in tree2.body if not isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))]
        env2 = {}
        exec(compile(ast.Module(body=body2, type_ignores=[]), 'sources.py', 'exec'), env2)
        for _, rows in env2.get('SOURCES', []):
            for item in rows:
                if len(item) >= 3 and item[2]:
                    registered.add(item[2].rstrip('/'))
        cited = {url.rstrip('/') for row in self.notes.values() for text in [row['core'], row['md'], row['source'], *row['options'].values()]
                 for url in re.findall(r'\]\((https?://[^)\s]+)\)', text)}
        self.assertEqual(cited - registered, set())


class Compiler(unittest.TestCase):
    def folder(self, directory, content):
        p = Path(directory)
        for m in builder.MODULES:
            (p / (m + '.md')).write_text(content.get(m, '# Empty module\n'))
        return p

    def test_preserves_math_metadata_and_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.folder(tmp, {'atelier': '### atelier.r\n\nCore lead.\n\nUse $\\alpha/r$.\n\nTypical: 16\nSource: A paper\n\n#### low\n\nA small rank.\n'})
            row = builder.compile_notes(p)['atelier.r']
            self.assertEqual(row, {'core': 'Core lead.', 'md': 'Use $\\alpha/r$.', 'typical': '16', 'source': 'A paper', 'options': {'low': 'A small rank.'}})

    def test_option_concept_reference_preserves_display_math(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.folder(tmp, {'atelier': '### atelier.a\n\nChoose.\n\n#### r\n\nNote: atelier.r\n\n### atelier.r\n\nUse:\n\n$$\n\\alpha/r\n$$\n\nHere $r$ is rank.\nTypical: 16\nSource: A paper\n'})
            row = builder.compile_notes(p)['atelier.a']['options']['r']
            self.assertEqual(row, 'Use:\n\n$$\n\\alpha/r\n$$\n\nHere $r$ is rank.\n\nTypical: 16\n\nSource: A paper')

    def test_alias_and_option_sharing(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = self.folder(tmp, {'atelier': '### atelier.a\n\nCore\n\nBody\nTypical: One\n\n#### x\n\nOption.\n',
                                  'bistro': '### bistro.a\n\nAlias: atelier.a\n\n### bistro.b\n\nCore two\n\nOther body\nTypical: Two\nOptions: atelier.a\n'})
            rows = builder.compile_notes(p)
            self.assertEqual(rows['atelier.a'], rows['bistro.a'])
            self.assertEqual(rows['bistro.b']['options'], {'x': 'Option.'})
            rows['bistro.a']['options']['x'] = 'Changed'
            self.assertEqual(rows['atelier.a']['options']['x'], 'Option.')

    def test_r4_validator_rejects_missing_core_long_core_missing_source_and_sloptrim_hit(self):
        good_md = (
            'Low-rank adaptation freezes the base matrix $W_0$ and learns two low-rank matrices $B$ and $A$ whose product scales by $\\alpha / r$. '
            'On an M1 Max (32 GB), rank 16 trains in 10 seconds for 50 steps while keeping peak Metal memory under 2.4 GB. '
            'Start with rank 16.'
        )
        base = {'core': 'LoRA rank $r$ sets the inner bottleneck dimension of the adapter update.', 'md': good_md, 'typical': '16', 'source': 'Hu et al. (2021)', 'options': {}}
        validate_r4_note(self, 'atelier.test', base)
        with self.assertRaises(AssertionError):
            validate_r4_note(self, 'atelier.no_core', {**base, 'core': ''})
        with self.assertRaises(AssertionError):
            validate_r4_note(self, 'atelier.long_core', {**base, 'core': ' '.join(['word'] * 36)})
        with self.assertRaises(AssertionError):
            validate_r4_note(self, 'atelier.no_source', {**base, 'source': ''})
        if sloptrim_detect is not None:
            with self.assertRaises(AssertionError):
                validate_r4_note(self, 'atelier.slop', {**base, 'md': good_md + ' This delve into the tapestry of crucial landscape optimization serves as a testament.'})

    def test_rejects_duplicate_keys_options_missing_and_cyclic_references(self):
        cases = ['### atelier.x\nA\n### atelier.x\nB', '### atelier.x\n#### a\nA\n#### a\nB',
                 '### atelier.x\nAlias: atelier.missing', '### atelier.x\nAlias: atelier.y\n### atelier.y\nAlias: atelier.x',
                 '### atelier.x\nBody\nAlias: atelier.y', '### bistro.x\nWrong module',
                 '### atelier.x\n#### a\nNote: atelier.x', '### atelier.x\n#### a\nNote: atelier.missing',
                 '### atelier.x\n#### a\nNote: atelier.y\nExtra content']
        for content in cases:
            with self.subTest(content=content), tempfile.TemporaryDirectory() as tmp:
                p = self.folder(tmp, {'atelier': content})
                with self.assertRaises(ValueError):
                    builder.compile_notes(p)

    def test_slug_matches_page_contract(self):
        self.assertEqual(builder.slug('  Rank α / β · Size (MB)  '), 'rank-size-mb')
        self.assertEqual(builder.slug('Top-P (Nucleus)'), 'top-p-nucleus')

if __name__ == '__main__':
    unittest.main(verbosity=2)
