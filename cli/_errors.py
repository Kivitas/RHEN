"""Shared handling of user errors for the ``rhen-*`` command-line tools."""

from __future__ import annotations

import functools
import sys
from typing import Callable, Optional, Sequence


def report_user_errors(run: Callable[[Optional[Sequence[str]]], int]) -> Callable[[Optional[Sequence[str]]], int]:
    """Turn bad input (``ValueError``, ``OSError``) into one ``Error: ...`` line and exit code 1."""

    @functools.wraps(run)
    def wrapper(argv: Optional[Sequence[str]] = None) -> int:
        try:
            return run(argv)
        except (ValueError, OSError) as exc:
            sys.stderr.write(f"Error: {' '.join(str(exc).split())}\n")
            return 1

    return wrapper
