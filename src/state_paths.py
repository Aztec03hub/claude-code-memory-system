"""Where the memory system keeps its own state: the one place every script resolves it.

The memory FILES (the *.md corpus, MEMORY.md, MEMORY-FULL.md) stay in the Claude Code project memory directory.
Everything the system derives or records about itself (index, raw evidence, locks, cursors, logs, the live progress
log) lives in one directory that belongs to no project, so it exists no matter which folder a session starts in and it
survives reboots (unlike /tmp):

    ~/.claude/state/memory-curator/

CLAUDE_MEMORY_STATE_DIR overrides it (tests, the published repo). File names inside are unchanged from when this lived
under <memory-dir>/.index/.
"""
import os
from datetime import datetime
from zoneinfo import ZoneInfo

_CHICAGO = ZoneInfo("America/Chicago")

STATE_DIR = os.path.abspath(os.path.expanduser(
    os.environ.get("CLAUDE_MEMORY_STATE_DIR") or "~/.claude/state/memory-curator"))

LIVE_NAME = "claude-memory-curator.live"
LIVE_PATH = os.path.join(STATE_DIR, LIVE_NAME)


def stamp():
    """Date and time in the format Phil's now.sh uses, with seconds: 2026-10-22 02:41:23 PM CDT (America/Chicago)."""
    return datetime.now(_CHICAGO).strftime("%Y-%m-%d %I:%M:%S %p %Z")
