"""Inkling 2 (``inkling2_loop``): the model's own upstream forward on the generic layer, with owned attention modules.

The family loads, chats and serves with no code of its own (the generic layer runs mlx-vlm's forward per row). This package adds the speed
work: ``attention.SinkMaskAttention`` owns each attention module (``blocks/owned.py``) and builds the banded relative-position mask with the
sink column in one kernel (``arch/inkling2/attn_relbias.py``). Every manifest row is the generic layer's: nothing here changes what the layer is.
"""

from __future__ import annotations

from ..generic import BLOCKS as BLOCKS  # noqa: F401  (no shared block is engaged here: the generic declaration)
from ..generic import MANIFEST as MANIFEST  # noqa: F401
from .hooks import Inkling2Hooks as LOAD_HOOKS  # noqa: F401  (the engine's install hook, see arch/manifest.py)
