"""How to add an optional extra, for every error that needs one."""


def install_hint(extra: str) -> str:
    """The commands for the three ways Yunshu is installed."""
    return (
        f'uv tool install --reinstall --python 3.13 "yunshu[vision,{extra}]" '
        f'(pip: pip install "yunshu[{extra}]"; source checkout: uv sync --extra {extra})'
    )
