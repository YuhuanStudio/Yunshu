"""Make sandbox-denied paths look absent, as on a clean CI runner."""

import os
import sys


def install(denied):
    if sys.version_info < (3, 13):
        return

    def wrap(fn):
        def inner(path, *args, **kwargs):
            try:
                return fn(path, *args, **kwargs)
            except PermissionError:
                if (
                    isinstance(path, (str, bytes, os.PathLike))
                    and os.fspath(path)
                    and os.fsdecode(path).startswith(denied)
                ):
                    raise FileNotFoundError(
                        2, "No such file or directory", os.fspath(path)
                    ) from None
                raise

        # shutil tests function identity against these sets at import time.
        # The wrapper forwards every keyword and has the same capabilities.
        for name in ("supports_dir_fd", "supports_fd", "supports_follow_symlinks"):
            supported = getattr(os, name)
            if fn in supported:
                setattr(os, name, (supported - {fn}) | {inner})
        return inner

    os.stat, os.lstat = wrap(os.stat), wrap(os.lstat)
