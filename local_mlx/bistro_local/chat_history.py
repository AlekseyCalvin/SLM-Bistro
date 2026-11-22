"""Chat persistence for the lean host, with layout-scoped component identities.

Numeric Gradio ids are never restored into a different exported layout. The
conversation/message rows still remain available for export after a layout change.
Only chat components and JSON message states are retained; credentials and models
never enter this module. No framework imports.
"""
from __future__ import annotations

import hashlib
import json
from . import store


def layout_key(components):
    shape = [(str(cid), c.get('type'), c.get('props', {}).get('elem_id'), c.get('props', {}).get('label'))
             for cid, c in sorted(components.items(), key=lambda x: str(x[0]))]
    return hashlib.sha256(json.dumps(shape, sort_keys=True).encode()).hexdigest()


def save(session, layout, values, raw=None):
    s = store.default_store()
    key = str(session)
    data = {'layout': layout, 'values': store.clean(values), 'raw': store.clean(raw or {})}
    with s.transaction() as db:
        conv = s._put(db, 'conversation', 'session:' + layout, key, data)
        messages = store._messages(raw or {}) or store._messages(values)
        kept = set()
        for i, message in enumerate(messages):
            kept.add(s._put(db, 'message', conv, str(i), message, parent=conv, ordinal=i))
        for row in db.execute("SELECT id FROM rows WHERE kind='message' AND parent_id=? AND deleted_at IS NULL", (conv,)).fetchall():
            if row['id'] not in kept:
                s._delete_tree(db, row['id'])


def load(session, layout):
    row = store.default_store().row('conversation', session, namespace='session:' + layout)
    return row['data'] if row else {'values': {}, 'raw': {}}


class SessionValues(dict):
    """dict-compatible lazy recovery used by /api/boot as well as dispatch."""

    def __init__(self, layout):
        super().__init__()
        self.layout = layout

    def _restore(self, session):
        if session not in self:
            saved = load(session, self.layout)
            self[session] = saved['values']
            if saved.get('raw'):
                from .ui_host import CLIENT
                CLIENT.sessions.setdefault(session, saved['raw'])

    def get(self, session, default=None):
        self._restore(session)
        return super().get(session, default)

    def setdefault(self, session, default=None):
        self._restore(session)
        return super().setdefault(session, default)


def remember(session, layout, values, components, raw=None):
    chat = {str(cid): value for cid, value in values.items()
            if (components.get(int(cid), {}).get('type') == 'chatbot' and
                components.get(int(cid), {}).get('props', {}).get('type') != 'password')}
    # Keep the complete raw message history, never arbitrary model/analysis state.
    raw_chat = {str(cid): value for cid, value in (raw or {}).items()
                if isinstance(value, list) and (not value or store._messages(value))}
    if chat and all(not value for value in chat.values()):
        for cid, value in (raw or {}).items():
            if isinstance(value, list) and store._messages(value):
                raw[cid] = []
        raw_chat = {}  # CLEAR must not resurrect an older worker's raw messages.
    if not chat and not raw_chat:
        return
    save(session, layout, chat, raw_chat)
