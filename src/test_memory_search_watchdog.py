#!/usr/bin/env python3
"""Whole-hook watchdog (fixes A and D): a stalled hook exits 0, prints nothing, logs TIMEOUT.

Runs the real hook (memory-search.py run_hook) as a subprocess in a temp state dir and a
temp memory dir. Never touches ~/.claude.

    python3 test_memory_search_watchdog.py
"""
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
try:
    ms.run_hook()
except BaseException:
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
        return open(self.log).read().splitlines() if os.path.exists(self.log) else []

    def test_stall_exits_zero_silently_and_logs_timeout(self):
        p, secs = self.run_hook("stall")
        self.assertEqual(p.returncode, 0)
        self.assertLess(secs, 3)
        self.assertEqual(p.stdout, "")
        lines = self.lines()
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("TIMEOUT", lines[0])
        self.assertTrue(lines[0].endswith("hits=-"), lines[0])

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
