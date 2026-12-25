"""Shared handling of user errors for the ``rhen-*`` command-line tools."""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable, Sequence
from typing import Optional

from rhen.research.errors import UserInputError


def report_user_errors(run: Callable[[Optional[Sequence[str]]], int]) -> Callable[[Optional[Sequence[str]]], int]:
    """Turn bad input (``UserInputError``, ``OSError``) into one ``Error: ...`` line and exit code 1.

    Anything else, a plain ``ValueError`` included, is a bug and keeps its traceback.
    """

    @functools.wraps(run)
    def wrapper(argv: Optional[Sequence[str]] = None) -> int:
        try:
            return run(argv)
        except (UserInputError, OSError) as exc:
            sys.stderr.write(f"Error: {' '.join(str(exc).split())}\n")
            return 1

    return wrapper
