"""The cached whisper options must live in the writable runtime cache dir.

Installs in a read-only location (Nix store, OS packages, ``pip --target`` on a
read-only mount) cannot write next to the installed Python source.
"""

import json
import os
from pathlib import Path
from unittest import mock

from transcribe_anything import _cmd

OPTIONS = {"task": ["transcribe", "translate"], "language": ["en", "fr"]}


def test_whisper_options_cached_in_runtime_dir(tmp_path: Path) -> None:
    """Options are parsed once, then cached in and read from the runtime cache dir."""
    env = {"TRANSCRIBE_ANYTHING_CACHE_DIR": str(tmp_path)}
    with mock.patch.dict(os.environ, env), mock.patch.object(_cmd, "parse_whisper_options", return_value=OPTIONS) as parse:
        assert _cmd.get_whisper_options() == OPTIONS
        assert _cmd.get_whisper_options() == OPTIONS
    assert parse.call_count == 1
    assert json.loads((tmp_path / "WHISPER_OPTIONS.json").read_text()) == OPTIONS


def test_whisper_options_do_not_write_next_to_source(tmp_path: Path) -> None:
    """A read-only package directory must not break option loading."""
    env = {"TRANSCRIBE_ANYTHING_CACHE_DIR": str(tmp_path)}
    package_dir = Path(_cmd.__file__).parent
    real_write_text = Path.write_text

    def guarded_write_text(self: Path, *args, **kwargs):  # type: ignore[no-untyped-def]
        if self.parent == package_dir:
            raise OSError(30, "Read-only file system", str(self))
        return real_write_text(self, *args, **kwargs)

    with mock.patch.dict(os.environ, env), mock.patch.object(Path, "write_text", guarded_write_text), mock.patch.object(_cmd, "parse_whisper_options", return_value=OPTIONS):
        assert _cmd.get_whisper_options() == OPTIONS
