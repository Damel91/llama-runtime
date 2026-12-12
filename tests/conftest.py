"""Session-wide isolation so the suite never writes this machine's own state.

The relay resolves the OpenCode configuration directory from ``OPENCODE_CONFIG_DIR``
and otherwise falls back to ``XDG_CONFIG_HOME/opencode`` or ``~/.config/opencode``.
A test that calls the relay's ``POST /api/admin/opencode/apply`` route therefore
writes the OpenCode configuration of the machine running the suite, which is a host
side effect no test in this repository is allowed to have. The whole session points
that variable at a temporary directory created for the run, and refuses to start if
the target ever resolves back to the machine's own directory.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest


def _machine_default_directory() -> Path:
    """The directory the relay would write when no override is present."""
    xdg = Path(os.environ.get("XDG_CONFIG_HOME", ""))
    base = xdg if xdg.is_absolute() else Path.home() / ".config"
    return (base / "opencode").resolve()


@pytest.fixture(autouse=True, scope="session")
def isolated_opencode_config_dir(tmp_path_factory):
    """Keep every OpenCode write of the suite inside this run's temporary tree."""
    directory = (tmp_path_factory.mktemp("opencode-config") / "opencode").resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if directory == _machine_default_directory():
        raise RuntimeError(
            "OPENCODE_CONFIG_DIR would point at this machine's OpenCode "
            "configuration; tests must write only inside a temporary directory"
        )
    previous = os.environ.get("OPENCODE_CONFIG_DIR")
    os.environ["OPENCODE_CONFIG_DIR"] = str(directory)
    try:
        yield directory
    finally:
        if previous is None:
            del os.environ["OPENCODE_CONFIG_DIR"]
        else:
            os.environ["OPENCODE_CONFIG_DIR"] = previous
