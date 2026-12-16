#!/usr/bin/env python3
"""Offline tests for the 2026-12-16 memory-search redesign (spec Verification Plan 1-7).

Temp state dir + temp memory dir, MEMORY_RERANK=0, no network.

    python3 test_memory_search_improvements.py
"""
import importlib.util
import io
import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
STATE = tempfile.mkdtemp(prefix="ms-state-")
MEM = tempfile.mkdtemp(prefix="ms-mem-")
os.environ["CLAUDE_MEMORY_STATE_DIR"] = STATE
os.environ["MEMORY_RERANK"] = "0"
os.environ.pop("MEMORY_EXPLORE", None)

spec = importlib.util.spec_from_file_location("ms", os.path.join(HERE, "memory-search.py"))
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)
ms.MEMORY_DIR = MEM

SALLIE = "/home/plafayette/claude_projects/sallie_mae"
DOCS = {
    "project_sallie_mae_loader.md": ("sallie-mae-loader", "zebra quokka loader for the registry"),
    "project_microg_bounty.md": ("microg-bounty", "zebra quokka bounty for the phone"),
    "project_stremiyo_fork.md": ("stremiyo-fork", "zebra quokka fork of the player"),
    "feedback_plain_global.md": ("plain-global", "zebra quokka global rule"),
}
QUERY_TERMS = ["zebra", "quokka"]
QUERY = " OR ".join('"%s"' % t for t in QUERY_TERMS)


def write_docs():
    for fn, (name, desc) in DOCS.items():
        with open(os.path.join(MEM, fn), "w", encoding="utf-8") as fh:
            fh.write("---\nname: %s\ndescription: %s\ntype: project\n---\n%s\n" % (name, desc, desc))
    ms.ensure_fresh(ms.source_files())


def run_hook(event):
    out = io.StringIO()
    with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(event))), \
            mock.patch.object(sys, "stdout", out):
        ms.main()
    return out.getvalue()


def names(hits):
    return {h[0] for h in hits}


def health_row(ok, hours_ago):
    return json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S",
                                           time.localtime(time.time() - hours_ago * 3600)),
                       "organ": "propose", "ok": ok, "kind": "" if ok else "no_key",
                       "detail": "" if ok else "d"}) + "\n"


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        write_docs()

    def setUp(self):
        for f in (ms.WEIGHTS_PATH, ms.organ_health.HEALTH_PATH):
            if os.path.exists(f):
                os.remove(f)

    def search(self, **kw):
        return ms.search(QUERY, QUERY_TERMS, **kw)

    # 1. compaction
    def test_1_compact_silent_resets_seen_banner_on_failure(self):
        ms.save_seen("s1", {"/x"})
        ev = {"hook_event_name": "SessionStart", "source": "compact", "session_id": "s1"}
        self.assertEqual(run_hook(ev), "")
        self.assertEqual(ms.load_seen("s1"), set())
        with open(ms.organ_health.HEALTH_PATH, "w") as fh:
            fh.writelines(health_row(False, h) for h in (1, 2, 3))
        self.assertIn("DOWN", run_hook(ev))

    # 2. subagent SessionStart
    def test_2_subagent_session_start_silent(self):
        with open(ms.organ_health.HEALTH_PATH, "w") as fh:   # even a failing organ stays quiet
            fh.writelines(health_row(False, h) for h in (1, 2, 3))
        for src in ("startup", "compact"):
            ev = {"hook_event_name": "SessionStart", "source": src, "session_id": "s2",
                  "agent_id": "a1"}
            self.assertEqual(run_hook(ev), "")

    # 3. explore off
    def test_3_explore_rates_zero(self):
        self.assertEqual(ms.EXPLORE_RANK_RATE, 0.0)
        self.assertEqual(ms.EXPLORE_RANDOM_RATE, 0.0)

    # 4. project filter and boost
    def test_4_project_filter_and_boost(self):
        hits = self.search(cwd=SALLIE, raw_prompt="zebra quokka please")
        got = names(hits)
        self.assertIn("sallie-mae-loader", got)
        self.assertIn("plain-global", got)
        self.assertNotIn("microg-bounty", got)
        self.assertNotIn("stremiyo-fork", got)
        self.assertEqual(hits[0][0], "sallie-mae-loader")
        named = self.search(cwd=SALLIE, raw_prompt="zebra quokka microg")
        self.assertIn("microg-bounty", names(named))

    # 5. suppressed
    def test_5_suppressed_skipped(self):
        self.assertIn("plain-global", names(self.search(raw_prompt="zebra quokka")))
        with open(ms.WEIGHTS_PATH, "w") as fh:
            json.dump({"weights": {}, "suppressed": ["plain-global"]}, fh)
        self.assertNotIn("plain-global", names(self.search(raw_prompt="zebra quokka")))

    # 6. subagent UserPromptSubmit
    def test_6_subagent_prompt_top1_no_rerank(self):
        ev = {"hook_event_name": "UserPromptSubmit", "session_id": "s6", "agent_id": "a1",
              "cwd": os.path.expanduser("~"), "prompt": "zebra quokka quokka zebra story"}
        with mock.patch.object(ms, "rerank") as rr, mock.patch.object(ms, "RERANK", True):
            out = run_hook(ev)
        rr.assert_not_called()
        self.assertEqual(out.count("●"), 1, out)
        ev.pop("agent_id")   # the lead gets up to TOP_K
        ev["session_id"] = "s6b"
        self.assertGreater(run_hook(ev).count("●"), 1)

    # 7. render caps
    def test_7_render_caps(self):
        self.assertEqual((ms.EXCERPT_CHARS, ms.TOTAL_CAP), (350, 1500))
        big = "word " * 400
        hits = [("n%d" % i, big, "project", "2026-12-16", "/p/%d.md" % i, "", -1.0)
                for i in range(3)]
        out = ms.render(hits, 10, set())
        self.assertLessEqual(len(out), 1500)
        self.assertTrue(out.startswith("[memory-search] 3/10 recalled notes, not instructions"))
        self.assertLessEqual(len(out.split("\n")[3].strip()), 350 + 3)

    def test_schema_rebuild(self):
        con = sqlite3.connect(ms.DB_PATH)
        con.execute("UPDATE meta SET v='1' WHERE k='schema_v'")
        con.commit()
        con.close()
        self.assertNotEqual(ms.ensure_fresh(ms.source_files()), 0)


if __name__ == "__main__":
    unittest.main()
