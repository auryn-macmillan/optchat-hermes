"""Regression tests for log integrity and the current-turn boundary.

Run with: python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The plugin is not a pip package; load it under a valid package name so the relative
# ``.prompt`` import in core.py resolves.
spec = importlib.util.spec_from_file_location(
    "optchat_pkg", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
)
assert spec and spec.loader
pkg = importlib.util.module_from_spec(spec)
sys.modules["optchat_pkg"] = pkg
spec.loader.exec_module(pkg)

from optchat_pkg.core import Store  # noqa: E402

# engine.py imports the host's ContextEngine base class. Stub just enough for _boundary.
agent_mod = types.ModuleType("agent")
agent_mod.__path__ = []
sys.modules.setdefault("agent", agent_mod)
ce_mod = types.ModuleType("agent.context_engine")


class _ContextEngine:
    compression_count = 0

    def update_from_response(self, usage):
        pass

    def update_model(self, *args, **kwargs):
        pass


ce_mod.ContextEngine = _ContextEngine
sys.modules.setdefault("agent.context_engine", ce_mod)

from optchat_pkg.engine import OptChatEngine  # noqa: E402


def _messages(n: int):
    out = []
    for i in range(n):
        out.append({"role": "user", "content": f"u{i}", "message_uid": f"u{i}", "timestamp": i})
        out.append({"role": "assistant", "content": f"a{i}", "message_uid": f"a{i}", "timestamp": i + 0.5})
    return out


class StoreIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        self.sid = "test"
        self.msgs = _messages(30)

    def tearDown(self):
        shutil.rmtree(self.home, ignore_errors=True)

    def test_duplicate_ids_require_rebuild(self):
        store = Store(self.sid, self.home, None)
        store.ingest(self.msgs)
        p = self.home / "optchat" / self.sid / "main.jsonl"
        records = [json.loads(line) for line in p.read_text().splitlines()]
        records.insert(2, dict(records[2]))
        p.write_text("\n".join(json.dumps(r) for r in records) + "\n")
        store.close()

        reloaded = Store(self.sid, self.home, None)
        self.assertTrue(reloaded.needs_rebuild)
        self.assertEqual(reloaded.T, 0)
        reloaded.rebuild(self.msgs)
        self.assertFalse(reloaded.needs_rebuild)
        self.assertGreater(reloaded.T, 0)
        self.assertTrue(reloaded._valid_view())
        reloaded.close()

    def test_stale_view_is_repaired(self):
        store = Store(self.sid, self.home, None)
        store.ingest(self.msgs)
        store.close()
        vp = self.home / "optchat" / self.sid / "view.json"
        vp.write_text(json.dumps({"covered": 10_000, "lines": [[0, 0]]}))
        reloaded = Store(self.sid, self.home, None)
        self.assertLessEqual(reloaded.covered, reloaded.T)
        self.assertTrue(reloaded._valid_view())
        reloaded.close()

    def test_rebuild_bootstraps_a_bounded_view(self):
        store = Store(self.sid, self.home, None)
        store.rebuild(self.msgs)
        self.assertGreaterEqual(store.T, 16)
        self.assertEqual(store.covered, store.T)
        self.assertTrue(store._valid_view())
        self.assertTrue(store.render_view())
        self.assertLessEqual(store.view_bytes(), store.high)
        store.close()


class BoundaryTests(unittest.TestCase):
    def test_latest_user_is_never_covered(self):
        class S:
            covered = 5
            T = 20
            uid_index = {"u0": 0, "a0": 1, "u1": 2, "a1": 3, "u2": 4}

        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "old", "message_uid": "u0"},
            {"role": "assistant", "content": "old", "message_uid": "a0"},
            {"role": "user", "content": "new question", "message_uid": "u-new"},
            {"role": "tool", "content": "tool result", "message_uid": "t-new"},
        ]
        lead, split, replaced = OptChatEngine._boundary(messages, S())
        self.assertEqual((lead, split), (1, 3))
        self.assertEqual(replaced, 2)

    def test_empty_placeholder_messages_do_not_break_alignment(self):
        # Bot Chat incident 2026-12-07: the host persists empty assistant rows
        # ("[interrupt: no assistant output]") that _expand never logs; their
        # uids are absent from the store index and must be skipped, not treated
        # as divergence (which failed open to the raw transcript every turn).
        class S:
            covered = 6
            T = 20
            uid_index = {"u0": 0, "a0": 1, "u1": 2, "a1": 3, "u2": 4, "a2": 5}

        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "old", "message_uid": "u0"},
            {"role": "assistant", "content": "old", "message_uid": "a0"},
            {"role": "user", "content": "mid", "message_uid": "u1"},
            {"role": "assistant", "content": "", "message_uid": "placeholder"},
            {"role": "user", "content": "new question", "message_uid": "u-new"},
            {"role": "tool", "content": "tool result", "message_uid": "t-new"},
        ]
        lead, split, replaced = OptChatEngine._boundary(messages, S())
        self.assertEqual((lead, split), (1, 5))
        self.assertEqual(replaced, 3)

    def test_unmapped_message_still_fails_open(self):
        # A message that WOULD be logged but is missing from the store is real
        # divergence: the swap must still refuse rather than skip uncovered
        # history.
        class S:
            covered = 6
            T = 20
            uid_index = {"u0": 0, "a0": 1}

        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "old", "message_uid": "u0"},
            {"role": "assistant", "content": "real but missing", "message_uid": "a-missing"},
            {"role": "user", "content": "new", "message_uid": "u1"},
        ]
        lead, split, replaced = OptChatEngine._boundary(messages, S())
        self.assertEqual((lead, split, replaced), (1, 2, 1))


if __name__ == "__main__":
    unittest.main()
