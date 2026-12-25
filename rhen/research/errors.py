"""Errors caused by what the caller passed in, as opposed to bugs."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager


class UserInputError(ValueError):
    """A bad argument, file or value; command-line tools print it as one ``Error:`` line."""


@contextmanager
def user_input() -> Iterator[None]:
    """Report a ``ValueError``/``TypeError`` raised while reading user input as ``UserInputError``."""
    try:
        yield
    except UserInputError:
        raise
    except (ValueError, TypeError) as exc:
        raise UserInputError(str(exc)) from exc
