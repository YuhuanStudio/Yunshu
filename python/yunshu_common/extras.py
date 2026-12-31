"""How to add an optional extra, for every error that needs one."""

#: The picture engines' code. Not a published requirement: it asks for an older MLX than Yunshu runs, so
#: ``yunshu install imagegen`` adds it without its requirements (the ``imagegen`` extra names those).
MFLUX = "mflux==0.24.0"
AFTER_IMAGEGEN = "yunshu install imagegen"


def install_hint(extra: str) -> str:
    """The commands for the three ways Yunshu is installed."""
    then = f", then `{AFTER_IMAGEGEN}`" if extra == "imagegen" else ""
    return (
        f'uv tool install --reinstall --python 3.13 "yunshu[vision,{extra}]"{then} '
        f'(pip: pip install "yunshu[{extra}]"{then}; source checkout: uv sync --extra {extra})'
    )
