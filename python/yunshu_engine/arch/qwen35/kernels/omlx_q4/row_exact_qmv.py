from . import moe_verify_gather  # noqa: F401  (the shared source imports its sibling under this package)
from .._variant import load_variant

load_variant(__name__, "omlx", "row_exact_qmv", variant="q4")
