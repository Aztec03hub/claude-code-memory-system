#!/usr/bin/env python3
"""Whole-hook watchdog (fixes A and D): a stalled hook exits 0, prints nothing, logs TIMEOUT.

Runs the real hook (memory-search.py run_hook) as a subprocess in a temp state dir and a
temp memory dir. Never touches ~/.claude.

    python3 test_memory_search_watchdog.py
"""
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))

# Loads the module, points it at the temp memory dir, optionally stalls search(), runs the entry point.
WRAPPER = r"""
import importlib.util, os, sys, time
spec = importlib.util.spec_from_file_location("ms", os.path.join(sys.argv[1], "memory-search.py"))
ms = importlib.util.module_from_spec(spec); spec.loader.exec_module(ms)
ms.MEMORY_DIR = sys.argv[2]
if sys.argv[3] == "stall":
    ms.search = lambda *a, **k: time.sleep(30)
if sys.argv[3] == "raise":
    def boom(*a, **k): raise RuntimeError("search exploded")
    ms.search = boom
hook = ms.run_hook   # a missing entry point must fail loudly, not be swallowed below
try:
    hook()
except Exception:   # like __main__: the hook's own errors never escape (they are logged by oops)
    pass
sys.exit(0)
"""
EVENT = {"hook_event_name": "UserPromptSubmit", "session_id": "wd1",
         "prompt": "zebra quokka loader please"}


class T(unittest.TestCase):
    def setUp(self):
        self.state = tempfile.mkdtemp(prefix="ms-wd-state-")
        self.mem = tempfile.mkdtemp(prefix="ms-wd-mem-")
        with open(os.path.join(self.mem, "project_a.md"), "w") as fh:
            fh.write("---\nname: a\ndescription: zebra quokka loader\ntype: project\n---\nzebra quokka loader\n")
        self.log = os.path.join(self.state, "recall.log")

    def run_hook(self, mode):
        env = dict(os.environ, CLAUDE_MEMORY_STATE_DIR=self.state, MEMORY_RERANK="0",
                   MEMORY_HOOK_DEADLINE="1")
        t0 = time.time()
        p = subprocess.run([sys.executable, "-c", WRAPPER, HERE, self.mem, mode],
                           input=json.dumps(EVENT), capture_output=True, text=True,
                           env=env, timeout=20)
        return p, time.time() - t0

    def lines(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log) as fh:
            return fh.read().splitlines()

    def test_stall_exits_zero_silently_and_logs_timeout(self):
        p, secs = self.run_hook("stall")
        self.assertEqual(p.returncode, 0)
        self.assertLess(secs, 3)
        self.assertEqual(p.stdout, "")
        lines = self.lines()
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("TIMEOUT event=UserPromptSubmit", lines[0])
        self.assertTrue(lines[0].endswith("hits=-"), lines[0])

    def test_search_exception_logs_one_cut_line(self):
        p, _ = self.run_hook("raise")
        self.assertEqual(p.returncode, 0)
        self.assertEqual(p.stdout, "")
        lines = self.lines()
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("q=CUT", lines[0])

    def test_blocked_log_write_still_exits_zero(self):
        with open(self.log, "a") as held:
            fcntl.flock(held.fileno(), fcntl.LOCK_EX)   # another open file description holds recall.log
            p, secs = self.run_hook("stall")
        self.assertEqual(p.returncode, 0)
        self.assertLess(secs, 3)
        self.assertEqual(p.stdout, "")

    def test_bad_deadline_env_falls_back(self):
        env = dict(os.environ, MEMORY_HOOK_DEADLINE="abc", CLAUDE_MEMORY_STATE_DIR=self.state)
        p = subprocess.run([sys.executable, "-c", "import importlib.util as u,sys;"
                            "s=u.spec_from_file_location('m',sys.argv[1]);m=u.module_from_spec(s);"
                            "s.loader.exec_module(m);print(m.HOOK_DEADLINE)",
                            os.path.join(HERE, "memory-search.py")],
                           capture_output=True, text=True, env=env, timeout=20)
        self.assertEqual(p.stdout.strip(), "8.0", p.stderr)

    def test_normal_run_logs_one_normal_line(self):
        p, secs = self.run_hook("normal")
        self.assertEqual(p.returncode, 0)
        lines = self.lines()
        self.assertEqual(len(lines), 1, lines)
        self.assertNotIn("TIMEOUT", lines[0])
        self.assertIn("q=src=", lines[0])
        self.assertIn("zebra", p.stdout)


if __name__ == "__main__":
    unittest.main()
