"""Run crew batch children at low CPU/IO priority (#1168).

Provider sessions and script-test pytest runs compete with latency-sensitive
memory writers on the same host. Prefixing their argv with ``nice``/``ionice``
lowers only those children; crew servers and short git/gh calls are untouched.

Both wrappers ``exec`` the real command, so the spawned pid *is* the batch
child and pid/pgid-based timeout kills (#1137) keep working unchanged.
Off by default: ``AGENT_CREW_BATCH_NICE=1`` opts in. The offline replay, with
the load children sampled at nice 10 / best-effort 7, showed lock waits for a
nice-0 writer getting worse while batch writers holding the same SQLite lock
ran niced (docs/evidence/replay_1168_batch_nice.json), so a host-wide default
needs an explicit rollout decision, not this change.
"""

from __future__ import annotations

import logging
import os
import shutil
from typing import Sequence

logger = logging.getLogger(__name__)

NICE_INCREMENT = "10"
_missing_logged: set[str] = set()


def batch_nice_enabled() -> bool:
    return os.environ.get("AGENT_CREW_BATCH_NICE", "0").strip() == "1"


def batch_prefix(enabled: bool | None = None) -> list[str]:
    """argv prefix for a batch child; empty unless opted in and installed.

    ``enabled`` overrides the env opt-in; the offline replay passes it so each
    arm's treatment does not depend on the environment it inherited.

    ``nice`` adds to the parent's niceness and the kernel caps it at 19, so an
    already-niced crew never errors. ``ionice -t`` runs the command even when
    the IO class cannot be set. A missing binary is skipped and logged once.
    """
    if not (batch_nice_enabled() if enabled is None else enabled):
        return []
    prefix: list[str] = []
    for name, args in (("nice", ["-n", NICE_INCREMENT]),
                       ("ionice", ["-c2", "-n7", "-t"])):
        path = shutil.which(name)
        if path:
            prefix += [path, *args]
        elif name not in _missing_logged:
            _missing_logged.add(name)
            logger.warning("batch priority: %s not found; batch children run without it", name)
    return prefix


def batch_argv(argv: Sequence[str], *, enabled: bool | None = None) -> list[str]:
    """Return ``argv`` wrapped to run at batch priority."""
    return [*batch_prefix(enabled), *argv]
