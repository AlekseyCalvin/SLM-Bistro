"""Durable local state, independent of the live /api/state notification bus.

Stdlib only. One internal-disk SQLite/WAL database; JSON imports are read-only.
The document adapter keeps callers' data shapes while indexing courses, messages,
recipes and library facts as individually addressable, sync-ready rows. Files of
weights/logs remain files. No connection survives a call (or crosses a fork).
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import re
import queue
import secrets
import sqlite3
import threading
import time

_ALPHABET = '0123456789ABCDEFGHJKMNPQRSTVWXYZ'
_ID_LOCK = threading.Lock()
_LAST = [0, 0]
_SECRET = re.compile(r'^(?:password|secret|api[_ -]?key|access[_ -]?token|hf[_ -]?token|hub[_ -]?token|authorization|openrouter[_ -]?key)$', re.I)
_CACHE = {}
_CACHE_LOCK = threading.Lock()


def new_id():
    """Monotonic ULID: millisecond time plus 80 random bits, Crockford base32."""
    with _ID_LOCK:
        now = max(int(time.time() * 1000), _LAST[0])
        random = _LAST[1] + 1 if now == _LAST[0] else secrets.randbits(80)
        if random >= 1 << 80:
            now, random = now + 1, 0
        _LAST[:] = [now, random]
        n = (now << 80) | random
        return ''.join(_ALPHABET[(n >> (5 * i)) & 31] for i in range(25, -1, -1))


def clean(value, key=''):
    """Credentials belong in the credential store, never in a sync archive."""
    if _SECRET.fullmatch(str(key)) or re.search(r'(?:^|[_ -])(?:api[_ -]?key|access[_ -]?token|secret|password)$', str(key), re.I):
        return '[redacted]'
    if isinstance(value, dict):
        return {str(k): clean(v, k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return clean(dataclasses.asdict(value))
    if hasattr(value, 'model_dump'):
        return clean(value.model_dump(mode='json'))
    if isinstance(value, str):
        value = re.sub(r'\bhf_[A-Za-z0-9]{16,}\b|\bsk-[A-Za-z0-9_-]{20,}\b', '[redacted]', value)
        return re.sub(r'(?i)([?&](?:token|api_key|access_token|key)=)[^&\s]+', r'\1[redacted]', value)
    return value


def _json(value):
    return json.dumps(clean(value), ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _raw(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {} if default is None else default


class Store:
    """A store can be opened without importing paths or any model framework.

    `settings` and `root` are device-local mount locations, not database keys.
    `rows` keys are ULIDs; legacy ids are aliases in (kind, namespace, key).
    Every changed row and tombstone has an atomic append-only change record.
    """

    def __init__(self, database, *, settings=None, root=None, background_hashes=False):
        self.database = Path(database).expanduser().absolute()
        self.settings = Path(settings or self.database.parent).expanduser().absolute()
        self.root = Path(root or self.settings / 'data').expanduser().absolute()
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            mode = db.execute('PRAGMA journal_mode=WAL').fetchone()[0]
            if mode.lower() != 'wal':
                raise RuntimeError('The state database requires a filesystem that supports SQLite WAL')
            version = db.execute('PRAGMA user_version').fetchone()[0]
            if version > 1:
                raise ValueError('This state database was written by a newer Bistro')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS rows(
                    id TEXT PRIMARY KEY,kind TEXT NOT NULL,namespace TEXT NOT NULL,
                    legacy_key TEXT NOT NULL,parent_id TEXT REFERENCES rows(id),ordinal INTEGER NOT NULL DEFAULT 0,
                    data TEXT NOT NULL,updated_at INTEGER NOT NULL,deleted_at INTEGER,
                    device_id TEXT NOT NULL,revision INTEGER NOT NULL,
                    UNIQUE(kind,namespace,legacy_key));
                CREATE INDEX IF NOT EXISTS rows_parent ON rows(parent_id,kind,ordinal);
                CREATE INDEX IF NOT EXISTS rows_kind ON rows(kind,namespace,deleted_at);
                CREATE TABLE IF NOT EXISTS changes(
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,id TEXT UNIQUE NOT NULL,
                    row_id TEXT NOT NULL REFERENCES rows(id),kind TEXT NOT NULL,
                    updated_at INTEGER NOT NULL,device_id TEXT NOT NULL,operation TEXT NOT NULL,
                    revision INTEGER NOT NULL,data TEXT NOT NULL);
                CREATE TRIGGER IF NOT EXISTS changes_no_update BEFORE UPDATE ON changes
                    BEGIN SELECT RAISE(ABORT,'change log is append-only'); END;
                CREATE TRIGGER IF NOT EXISTS changes_no_delete BEFORE DELETE ON changes
                    BEGIN SELECT RAISE(ABORT,'change log is append-only'); END;
                CREATE TABLE IF NOT EXISTS imports(
                    source TEXT PRIMARY KEY,sha256 TEXT NOT NULL,document_id TEXT NOT NULL REFERENCES rows(id),
                    imported_at INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS event_files(
                    source TEXT PRIMARY KEY,run_id TEXT NOT NULL REFERENCES rows(id),
                    offset INTEGER NOT NULL,inode TEXT NOT NULL);
                PRAGMA user_version=1;
            ''')
            db.execute('INSERT OR IGNORE INTO meta VALUES(?,?)', ('device_id', new_id()))
            self.device_id = db.execute("SELECT value FROM meta WHERE key='device_id'").fetchone()[0]
            db.commit()
        self._hashes = {}
        self._background_hashes = background_hashes
        self._hash_queue = queue.Queue()
        self._queued = set()
        self._hash_lock = threading.Lock()
        self._hash_thread = None
        stat = self.database.stat()
        self._identity = (stat.st_dev, stat.st_ino, getattr(stat, 'st_birthtime', None))
        for suffix in ('', '-wal', '-shm'):
            try:
                os.chmod(str(self.database) + suffix, 0o600)
            except FileNotFoundError:
                pass

    def _connect(self):
        db = sqlite3.connect(self.database, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA synchronous=FULL')
        return contextlib.closing(db)

    @contextlib.contextmanager
    def transaction(self):
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            try:
                yield db
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def _put(self, db, kind, namespace, key, value, *, parent=None, ordinal=0, deleted=False):
        key = str(key)
        data = _json(value)
        old = db.execute('SELECT * FROM rows WHERE kind=? AND namespace=? AND legacy_key=?', (kind, namespace, key)).fetchone()
        if old and old['data'] == data and bool(old['deleted_at']) == deleted and old['parent_id'] == parent and old['ordinal'] == ordinal:
            return old['id']
        rid = old['id'] if old else new_id()
        now = max(time.time_ns() // 1000, old['updated_at'] + 1 if old else 0)
        rev = old['revision'] + 1 if old else 1
        db.execute('''INSERT INTO rows VALUES(?,?,?,?,?,?,?,?,?,?,?)
                      ON CONFLICT(id) DO UPDATE SET parent_id=excluded.parent_id,ordinal=excluded.ordinal,
                      data=excluded.data,updated_at=excluded.updated_at,deleted_at=excluded.deleted_at,
                      device_id=excluded.device_id,revision=excluded.revision''',
                   (rid, kind, namespace, key, parent, ordinal, data, now, now if deleted else None, self.device_id, rev))
        snapshot = dict(db.execute('SELECT * FROM rows WHERE id=?', (rid,)).fetchone())
        snapshot['data'] = json.loads(snapshot['data'])
        db.execute('INSERT INTO changes(id,row_id,kind,updated_at,device_id,operation,revision,data) VALUES(?,?,?,?,?,?,?,?)',
                   (new_id(), rid, kind, now, self.device_id, 'delete' if deleted else 'put', rev, _json(snapshot)))
        return rid

    def put(self, kind, key, value, *, namespace='', parent=None, ordinal=0):
        with self.transaction() as db:
            return self._put(db, kind, namespace, key, value, parent=parent, ordinal=ordinal)

    def row(self, kind, key, *, namespace='', include_deleted=False):
        with self._connect() as db:
            row = db.execute('SELECT * FROM rows WHERE kind=? AND namespace=? AND legacy_key=?', (kind, namespace, str(key))).fetchone()
        return self._decode(row) if row and (include_deleted or row['deleted_at'] is None) else None

    @staticmethod
    def _decode(row):
        out = dict(row)
        out['data'] = json.loads(out['data'])
        return out

    def list(self, kind, *, namespace=None, parent=None, include_deleted=False):
        clauses, args = ['kind=?'], [kind]
        for col, value in (('namespace', namespace), ('parent_id', parent)):
            if value is not None:
                clauses.append(col + '=?')
                args.append(value)
        if not include_deleted:
            clauses.append('deleted_at IS NULL')
        with self._connect() as db:
            return [self._decode(r) for r in db.execute('SELECT * FROM rows WHERE ' + ' AND '.join(clauses) + ' ORDER BY ordinal,id', args)]

    def delete(self, kind, key, *, namespace=''):
        with self.transaction() as db:
            old = db.execute('SELECT * FROM rows WHERE kind=? AND namespace=? AND legacy_key=?', (kind, namespace, str(key))).fetchone()
            if old:
                self._delete_tree(db, old['id'])

    def _delete_tree(self, db, rid):
        # A fork is an independent timeline, not disposable content of its parent.
        for child in db.execute("SELECT id FROM rows WHERE parent_id=? AND kind!='run' AND deleted_at IS NULL", (rid,)).fetchall():
            self._delete_tree(db, child['id'])
        old = db.execute('SELECT * FROM rows WHERE id=?', (rid,)).fetchone()
        self._put(db, old['kind'], old['namespace'], old['legacy_key'], json.loads(old['data']),
                  parent=old['parent_id'], ordinal=old['ordinal'], deleted=True)

    def changes(self, since=0, limit=1000):
        with self._connect() as db:
            return [self._decode(r) for r in db.execute('SELECT * FROM changes WHERE seq>? ORDER BY seq LIMIT ?', (int(since), max(1, min(int(limit), 10000))))]

    def document_key(self, path):
        p = Path(path).expanduser().absolute()
        if p.name in ('course.json', 'backup-status.json'):
            with self._connect() as db:
                courses = db.execute("SELECT data FROM rows WHERE kind='course' AND deleted_at IS NULL").fetchall()
            for row in courses:
                c = json.loads(row['data'])
                if c.get('folder') and Path(c['folder']).expanduser().absolute() == p.parent:
                    return 'courses/' + str(c['id']) + '/' + p.name
            manifest = _raw(p.parent / 'course.json')
            if manifest.get('id'):
                return 'courses/' + str(manifest['id']) + '/' + p.name
        for name, base in (('settings', self.settings), ('data', self.root)):
            if p.is_relative_to(base):
                return name + '/' + p.relative_to(base).as_posix()
        return 'external/' + hashlib.sha256(str(p).encode()).hexdigest() + '/' + p.name

    def read_document(self, path, default=None):
        key = self.document_key(path)
        row = self.row('document', key, include_deleted=True)
        if row:
            return ({} if default is None else default) if row['deleted_at'] else row['data']
        try:
            self.import_document(path)
        except FileNotFoundError:
            return {} if default is None else default
        row = self.row('document', key)
        return row['data'] if row else ({} if default is None else default)

    def write_document(self, path, value):
        key = ('courses/' + str(value['id']) + '/course.json'
               if isinstance(value, dict) and value.get('schema') == 'bistro-course/2' else self.document_key(path))
        with self.transaction() as db:
            self._document(db, key, value)

    def save_project(self, course):
        registry_path = self.settings / 'course-library.json'
        self.read_document(registry_path)
        with self.transaction() as db:
            old = db.execute("SELECT data FROM rows WHERE kind='document' AND legacy_key='settings/course-library.json' AND deleted_at IS NULL").fetchone()
            registry = json.loads(old['data']) if old else {}
            registry.setdefault('courses', {})[course['id']] = {k: course[k] for k in ('id', 'title', 'folder', 'updated')}
            self._document(db, 'courses/' + str(course['id']) + '/course.json', course)
            self._document(db, 'settings/course-library.json', registry)

    def update_document(self, path, fn, default=None):
        # Import once outside the update, then read/modify/write under a DB write lock.
        self.read_document(path, default)
        key = self.document_key(path)
        with self.transaction() as db:
            row = db.execute("SELECT data,deleted_at FROM rows WHERE kind='document' AND namespace='' AND legacy_key=?", (key,)).fetchone()
            value = fn(json.loads(row['data']) if row and not row['deleted_at'] else ({} if default is None else default))
            self._document(db, key, value)
            return value

    def _document(self, db, key, value):
        value = clean(value)
        did = self._put(db, 'document', '', key, value)
        kept = set()

        def child(kind, alias, data, parent=did, ordinal=0):
            rid = self._put(db, kind, key, alias, data, parent=parent, ordinal=ordinal)
            kept.add(rid)
            return rid

        if isinstance(value, dict) and value.get('schema') == 'bistro-course/2':
            cid = child('course', value['id'], {k: v for k, v in value.items() if k not in ('events', 'activities', 'artifacts')})
            for collection, kind in (('activities', 'course_item'), ('events', 'course_event'), ('artifacts', 'artifact')):
                for i, item in enumerate(value.get(collection, [])):
                    data = dict(item)
                    if kind == 'artifact' and item.get('path'):
                        data = {'reference': self.reference(item['path']),
                                'metadata': {k: v for k, v in item.items() if k != 'path'}}
                    child(kind, item.get('id') or item.get('path') or str(i), data, cid, i)
            # The last snapshot of each chat group contains its complete message list.
            groups = {}
            for event in value.get('events', []):
                if event.get('kind') == 'conversation':
                    groups[event.get('group') or event['id']] = event
            for group, event in groups.items():
                conv = child('conversation', group, {'course_id': value['id'], 'group': group}, cid)
                messages = _messages(event.get('state', {}))
                for i, message in enumerate(messages):
                    child('message', str(group) + ':' + str(i), message, conv, i)
        elif '/courses/' in '/' + key and isinstance(value, dict) and value.get('tab'):
            cid = child('legacy_course', value.get('id', key), value)
            if value.get('tab') == 'bistro':
                conv = child('conversation', value.get('id', key), {'legacy_course': value.get('id')}, cid)
                for i, message in enumerate(_messages(value.get('state', {}))):
                    child('message', str(i), message, conv, i)
        elif '/templates/' in '/' + key or key.endswith('train_recipes.json'):
            for i, item in enumerate(value if isinstance(value, list) else [value]):
                child('recipe', str(item.get('tab', 'atelier')) + ':' + str(item.get('name', i)), item, ordinal=i)
        elif key == 'settings/settings.json' and isinstance(value, dict):
            for name, item in value.items():
                child('setting', name, item)
        elif '/registration/' in key or '/model_metadata/' in key or '/inference-metadata/' in key:
            child('library_fact', value.get('id', key) if isinstance(value, dict) else key, value)
        elif key.endswith(('library.json', 'favorites.json')) and isinstance(value, dict):
            for i, item in enumerate(value.get('items', [])):
                child('library_item', item.get('id') or item.get('path') or str(i), item, ordinal=i)
        for old in db.execute('SELECT id FROM rows WHERE namespace=? AND deleted_at IS NULL', (key,)).fetchall():
            if old['id'] not in kept:
                self._delete_tree(db, old['id'])
        return did

    def import_document(self, path, *, refresh=False):
        """First import wins; refresh never overwrites subsequent SQLite edits."""
        path = Path(path)
        raw = path.read_bytes()
        value = json.loads(raw)
        key = self.document_key(path)
        digest = hashlib.sha256(raw).hexdigest()
        with self.transaction() as db:
            old = db.execute("SELECT * FROM rows WHERE kind='document' AND namespace='' AND legacy_key=?", (key,)).fetchone()
            receipt = db.execute('SELECT * FROM imports WHERE source=?', (key,)).fetchone()
            if old:
                if not refresh or old['deleted_at'] or not receipt:
                    return old['id']
                # An external JSON writer may still own this document (handoff period).
                # Detect conflicts instead of silently rolling back a database edit.
                if receipt['sha256'] == digest:
                    return old['id']
                prior = db.execute('SELECT imported_at FROM imports WHERE source=?', (key,)).fetchone()[0]
                if old['updated_at'] > prior:
                    raise ValueError('JSON import conflicts with newer stored state: ' + key)
            did = self._document(db, key, value)
            db.execute('INSERT OR REPLACE INTO imports VALUES(?,?,?,?)', (key, digest, did, time.time_ns() // 1000))
            return did

    def import_legacy(self, *, course_folders=()):
        """Bounded manifest scan; never walks model caches, reads secrets, or edits sources."""
        files = []
        excluded = ('ui-layout-', 'lean-', 'execution-', 'runtime-', 'inference-runtime', 'ui-host', 'operation', 'secrets')
        if self.settings.exists():
            files += [p for p in self.settings.glob('*.json') if not p.name.startswith(('.', *excluded))]
        for base in (self.root / 'courses', self.root / 'templates', self.settings / 'registration', self.settings / 'model_metadata', self.settings / 'inference-metadata'):
            if base.exists():
                files += [p for p in base.rglob('*.json') if not any(x.startswith('.') for x in p.relative_to(base).parts)]
        registry = _raw(self.settings / 'course-library.json')
        folders = list(course_folders) + [e['folder'] for e in registry.get('courses', {}).values() if e.get('folder')]
        # Explicit registry references only. Disconnected folders are reported, not forgotten.
        for folder in folders:
            files += [Path(folder) / 'course.json']
            if (Path(folder) / 'backup-status.json').exists():
                files += [Path(folder) / 'backup-status.json']
        report = {'documents': 0, 'runs': 0, 'errors': []}
        for path in sorted(set(files)):
            try:
                self.import_document(path)
                report['documents'] += 1
            except (OSError, ValueError, TypeError, KeyError) as exc:
                report['errors'].append({'source': str(path), 'error': str(exc)})
        jobs = self.settings / 'jobs'
        for d in sorted(jobs.iterdir()) if jobs.exists() else []:
            if d.is_dir() and not d.name.startswith('.'):
                try:
                    self.index_run(d)
                    report['runs'] += 1
                except (OSError, ValueError, TypeError) as exc:
                    report['errors'].append({'source': str(d), 'error': str(exc)})
        return report

    def index_run(self, directory):
        """Read an append-only event file from its last complete byte boundary.

        Offsets, event ULIDs and changes commit together. Interrupted final lines
        wait for the next call. Truncation/replacement starts a new event generation.
        """
        directory = Path(directory)
        alias = directory.name
        spec, status = _raw(directory / 'spec.json'), _raw(directory / 'status.json')
        key = self.document_key(directory / 'events.jsonl')
        artifacts = []
        with self.transaction() as db:
            old = db.execute("SELECT id,deleted_at,data FROM rows WHERE kind='run' AND namespace='' AND legacy_key=?", (alias,)).fetchone()
            if old and old['deleted_at']:
                return old['id']
            parent = db.execute("SELECT id FROM rows WHERE kind='run' AND namespace='' AND legacy_key=?", (spec.get('parent'),)).fetchone()
            created = status.get('created') or (json.loads(old['data']).get('created') if old else None) or directory.stat().st_mtime
            rid = self._put(db, 'run', '', alias, {'spec': spec, 'status': status, 'created': created,
                            'directory': self.reference(directory, hash_file=False)},
                            parent=parent['id'] if parent else None)
            p = directory / 'events.jsonl'
            if not p.exists():
                return rid
            st = p.stat()
            inode = str(st.st_dev) + ':' + str(st.st_ino)
            prior = db.execute('SELECT * FROM event_files WHERE source=?', (key,)).fetchone()
            offset = prior['offset'] if prior and prior['inode'] == inode and st.st_size >= prior['offset'] else 0
            if prior and not offset and prior['offset']:
                for row in db.execute("SELECT id FROM rows WHERE kind IN ('run_event','artifact') AND parent_id=? AND deleted_at IS NULL", (rid,)).fetchall():
                    self._delete_tree(db, row['id'])
            with p.open('rb') as f:
                f.seek(offset)
                while True:
                    start = f.tell()
                    line = f.readline()
                    if not line or not line.endswith(b'\n'):
                        break
                    offset = f.tell()
                    try:
                        event = json.loads(line)
                    except ValueError:
                        continue
                    self._put(db, 'run_event', alias, str(start), {'offset': start, 'end': offset, 'event': event}, parent=rid, ordinal=start)
                    if event.get('kind') in ('artifact', 'checkpoint') and event.get('path'):
                        aid = self._put(db, 'artifact', alias, event['path'], {'reference': self.reference(event['path'], hash_file=False),
                                        'kind': event['kind'], 'step': event.get('step'), 'optimizer': event.get('optimizer')}, parent=rid)
                        artifacts.append(aid)
            db.execute('INSERT OR REPLACE INTO event_files VALUES(?,?,?,?)', (key, rid, offset, inode))
            # Finish an interrupted fingerprint after a host restart as well.
            artifacts += [r['id'] for r in db.execute("SELECT id FROM rows WHERE kind='artifact' AND parent_id=? AND deleted_at IS NULL", (rid,))]
        for aid in set(artifacts):
            if self._background_hashes:
                self._queue_hash(aid)
            else:
                self._finish_hash(aid)
        return rid

    def run_events(self, alias, since=0, limit=4000):
        row = self.row('run', alias)
        if not row:
            raise ValueError('No job ' + str(alias))
        since, limit = max(0, int(since)), max(1, int(limit))
        upper = since + (8 << 20)
        with self._connect() as db:
            rows = db.execute("SELECT data FROM rows WHERE kind='run_event' AND parent_id=? AND deleted_at IS NULL AND ordinal>=? AND ordinal<? ORDER BY ordinal DESC LIMIT ?",
                              (row['id'], since, upper, limit)).fetchall()
            cursor = db.execute('SELECT offset FROM event_files WHERE run_id=?', (row['id'],)).fetchone()
        events = [json.loads(r['data']) for r in reversed(rows)]
        events = [r for r in events if r['end'] <= upper]
        offset = max([since] + [r['end'] for r in events])
        if cursor and since <= cursor['offset'] <= upper:
            offset = cursor['offset']
        return {'events': [r['event'] for r in events], 'offset': offset}

    def _finish_hash(self, aid):
        with self._connect() as db:
            row = db.execute("SELECT * FROM rows WHERE id=? AND deleted_at IS NULL", (aid,)).fetchone()
        if not row:
            return
        data = json.loads(row['data'])
        if data['reference'].get('sha256') or not Path(row['legacy_key']).exists():
            return
        # Slow file reads stay OUTSIDE the write lock and off the STOP route.
        reference = self.reference(row['legacy_key'])
        with self.transaction() as db:
            current = db.execute('SELECT revision,deleted_at FROM rows WHERE id=?', (aid,)).fetchone()
            if current and current['revision'] == row['revision'] and current['deleted_at'] is None:
                data['reference'] = reference
                self._put(db, row['kind'], row['namespace'], row['legacy_key'], data,
                          parent=row['parent_id'], ordinal=row['ordinal'])

    def _queue_hash(self, aid):
        with self._hash_lock:
            if aid in self._queued:
                return
            self._queued.add(aid)
            self._hash_queue.put(aid)
            if self._hash_thread is None:
                self._hash_thread = threading.Thread(target=self._hash_worker, daemon=True, name='bistro-state-hashes')
                self._hash_thread.start()

    def _hash_worker(self):
        while True:
            aid = self._hash_queue.get()
            try:
                self._finish_hash(aid)
            except (OSError, ValueError, sqlite3.Error):
                # The unhashed reference remains explicit and is retried on indexing.
                pass
            finally:
                with self._hash_lock:
                    self._queued.discard(aid)
                self._hash_queue.task_done()

    def reference(self, path, *, hash_file=True):
        """Portable path/hash descriptor; file bytes never enter SQLite."""
        path = Path(path).expanduser().absolute()
        base_name, base = 'external', path.parent
        for name, root in (('data', self.root), ('settings', self.settings)):
            if path.is_relative_to(root):
                base_name, base = name, root
                break
        out = {'root': base_name, 'path': path.relative_to(base).as_posix(), 'sha256': None, 'bytes': None}
        if base_name == 'external':
            out['mount'] = hashlib.sha256(str(base).encode()).hexdigest()
        if path.is_file():
            stat = path.stat()
            out['bytes'] = stat.st_size
            if hash_file:
                key = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns)
                if key not in self._hashes:
                    h = hashlib.sha256()
                    with path.open('rb') as f:
                        for block in iter(lambda: f.read(1 << 20), b''):
                            h.update(block)
                    self._hashes[key] = h.hexdigest()
                out['sha256'] = self._hashes[key]
        elif path.is_dir() and hash_file:
            files = []
            for file in sorted(path.rglob('*')):
                if file.is_file() and not file.is_symlink() and not any(p.startswith('.') for p in file.relative_to(path).parts):
                    ref = self.reference(file)
                    files.append({'path': file.relative_to(path).as_posix(), 'sha256': ref['sha256'], 'bytes': ref['bytes']})
            out.update(files=files, bytes=sum(f['bytes'] for f in files), sha256=hashlib.sha256(_json(files).encode()).hexdigest())
        out['missing'] = not path.exists()
        return out

    def export_bundle(self, destination):
        with self._connect() as db:
            db.execute('BEGIN')
            value = {'schema': 'bistro-store/1', 'device_id': self.device_id,
                     'rows': [dict(r) for r in db.execute('SELECT * FROM rows ORDER BY rowid')],
                     'changes': [dict(r) for r in db.execute('SELECT * FROM changes ORDER BY seq')],
                     'event_files': [dict(r) for r in db.execute('SELECT * FROM event_files')]}
        _write_export(destination, value)
        return {'rows': len(value['rows']), 'changes': len(value['changes'])}

    def restore_bundle(self, source):
        value = _raw(source)
        if value.get('schema') != 'bistro-store/1':
            raise ValueError('Choose a Bistro state export')
        with self.transaction() as db:
            if db.execute('SELECT 1 FROM rows LIMIT 1').fetchone():
                raise ValueError('Restore requires an empty state database')
            db.execute('PRAGMA defer_foreign_keys=ON')
            columns = ('id', 'kind', 'namespace', 'legacy_key', 'parent_id', 'ordinal', 'data', 'updated_at', 'deleted_at', 'device_id', 'revision')
            for row in value['rows']:
                for name in ('id', 'device_id'):
                    if not re.fullmatch(r'[0-7][0123456789ABCDEFGHJKMNPQRSTVWXYZ]{25}', row[name]):
                        raise ValueError('Invalid ULID in state export')
                db.execute('INSERT INTO rows VALUES(?,?,?,?,?,?,?,?,?,?,?)', [row[c] for c in columns])
            columns = ('seq', 'id', 'row_id', 'kind', 'updated_at', 'device_id', 'operation', 'revision', 'data')
            for row in value['changes']:
                db.execute('INSERT INTO changes VALUES(?,?,?,?,?,?,?,?,?)', [row[c] for c in columns])
            for row in value.get('event_files', []):
                db.execute('INSERT INTO event_files VALUES(?,?,?,?)', [row[c] for c in ('source','run_id','offset','inode')])
        return {'rows': len(value['rows']), 'changes': len(value['changes'])}

    def export_legacy(self, destination):
        """Export documents to a NEW folder; never overwrites a source tree."""
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=False)
        count = 0
        for row in self.list('document'):
            relative = Path(row['legacy_key'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Unsafe document export path')
            _write_export(destination / relative, row['data'])
            count += 1
        for run in self.list('run'):
            if Path(run['legacy_key']).name != run['legacy_key'] or run['legacy_key'] in ('', '.', '..'):
                raise ValueError('Unsafe run export path')
            folder = destination / 'settings' / 'jobs' / run['legacy_key']
            _write_export(folder / 'spec.json', run['data']['spec'])
            _write_export(folder / 'status.json', run['data']['status'])
            with (folder / 'events.jsonl').open('x', encoding='utf-8') as f:
                for event in self.list('run_event', parent=run['id']):
                    f.write(_json(event['data']['event']) + '\n')
        return {'documents': count, 'runs': len(self.list('run'))}


def _messages(value):
    if isinstance(value, list):
        if value and all(isinstance(m, dict) and 'role' in m and 'content' in m for m in value):
            return value
        for item in value:
            found = _messages(item)
            if found:
                return found
    if isinstance(value, dict):
        for item in value.values():
            found = _messages(item)
            if found:
                return found
    return []


def _write_export(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def default_store():
    from . import paths
    database = Path(os.environ.get('BISTRO_STATE_DB') or paths.SETTINGS_DIR / 'state.sqlite3')
    # paths._read may use this adapter during its own import, before ROOT exists.
    root = getattr(paths, 'ROOT', None)
    if root is None:
        root = Path(os.environ.get('BISTRO_LOCAL_ROOT') or _raw(paths.SETTINGS_DIR / 'settings.json').get('root') or paths.SETTINGS_DIR / 'data')
    key = (str(database.absolute()), str(paths.SETTINGS_DIR), str(root), os.getpid())
    with _CACHE_LOCK:
        current = _CACHE.get(key)
        try:
            stat = database.stat()
            identity = (stat.st_dev, stat.st_ino, getattr(stat, 'st_birthtime', None))
        except FileNotFoundError:
            identity = None
        if current is None or current._identity != identity or stat.st_size < 100:
            _CACHE[key] = Store(database, settings=paths.SETTINGS_DIR, root=root, background_hashes=True)
        return _CACHE[key]


def manages(path):
    """Selective bridge for statefiles' owner; operational files keep their protocol.

    This function only classifies paths. It neither opens the DB nor scans disks.
    """
    from . import paths
    p = Path(path).expanduser().absolute()
    settings = Path(paths.SETTINGS_DIR).expanduser().absolute()
    if p.is_relative_to(settings):
        relative = p.relative_to(settings)
        return relative.as_posix() in {'settings.json','course-library.json','workspace.json','library.json',
                                      'file-library.json','favorites.json','train_recipes.json','skills.json','packs.json'} or (
            len(relative.parts) == 2 and relative.parts[0] in ('registration','model_metadata') and p.suffix == '.json')
    return p.name in ('course.json','backup-status.json')


# Drop-in persistence functions for settings/library owners; no JSON is written.
def read(path, default=None):
    return default_store().read_document(path, default)


def write(path, value):
    default_store().write_document(path, value)


def update(path, fn, default=None):
    return default_store().update_document(path, fn, default)


def save_project(course):
    return default_store().save_project(course)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('operation', choices=('import', 'export', 'export-json', 'restore', 'counts'))
    p.add_argument('--database', required=True)
    p.add_argument('--settings')
    p.add_argument('--root')
    p.add_argument('--file')
    a = p.parse_args()
    s = Store(a.database, settings=a.settings, root=a.root)
    if a.operation in ('export', 'export-json', 'restore') and not a.file:
        p.error('--file is required')
    if a.operation == 'import':
        result = s.import_legacy()
    elif a.operation == 'export':
        result = s.export_bundle(a.file)
    elif a.operation == 'export-json':
        result = s.export_legacy(a.file)
    elif a.operation == 'restore':
        result = s.restore_bundle(a.file)
    else:
        with s._connect() as db:
            result = {r[0]: r[1] for r in db.execute('SELECT kind,count(*) FROM rows WHERE deleted_at IS NULL GROUP BY kind')}
    print(json.dumps(result, ensure_ascii=False))
    if a.operation == 'import' and result['errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
