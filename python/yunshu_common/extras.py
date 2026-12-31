"""How to add an optional extra, for every error that needs one."""

#: The picture engines' code. Not a published requirement: it asks for an older MLX than Yunshu runs, so
#: ``yunshu install imagegen`` adds it without its requirements (the ``imagegen`` extra names those).
MFLUX = "mflux==0.25.0"
AFTER_IMAGEGEN = "yunshu install imagegen"


def install_hint(extra: str) -> str:
    """The commands for the ways Yunshu is installed. uv replaces the parts chosen before, so they are named again."""
    then = f", then `{AFTER_IMAGEGEN}`" if extra == "imagegen" else ""
    return (
        f'uv tool install --reinstall --python 3.13 "yunshu[vision,{extra}]"{then}, with every other part you use '
        f'(pip: pip install "yunshu[{extra}]"{then}; source checkout: uv sync --extra {extra})'
    )
