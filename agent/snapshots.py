"""Append-only per-iteration state snapshots — observability backbone.

Every node transition triggers `write_snapshot()`; the agent's loop never
mutates a previous snapshot. A reviewer can replay any run by reading the
files at state_snapshots/{run_id}/iter_{N}.json in order.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path

from agent.state import AgentState
from models import get_ledger


def write_snapshot(state: AgentState, run_id: str, state_version: int) -> str:
    """Write a snapshot at state_snapshots/{run_id}/iter_{N}.json.

    Returns the snap_id (e.g., 'iter_3') even on disk failure, so the caller's
    iteration_history stays consistent. Errors are logged to stderr but never
    crash the agent loop — observability is a nice-to-have, not load-bearing.
    """
    snap_id = f"iter_{state_version}"

    try:
        state_copy: dict = dict(state)
        # asdict() is safer than __dict__ for dataclasses (handles nested
        # dataclasses recursively, returns plain dicts JSON can serialize).
        state_copy["llm_log"] = [
            asdict(e) if is_dataclass(e) else dict(e.__dict__)
            for e in get_ledger()
        ]

        out_dir = Path("state_snapshots") / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{snap_id}.json"

        with out_path.open("w", encoding="utf-8") as f:
            json.dump(state_copy, f, indent=2, default=str)
    except Exception as e:
        # Disk full, permission denied, race with cleanup — none should crash
        # the agent. Surface the issue once but let the run continue.
        print(f"[snapshots] WARN: failed to write {snap_id}: {type(e).__name__}: {e}",
              file=sys.stderr)

    return snap_id
