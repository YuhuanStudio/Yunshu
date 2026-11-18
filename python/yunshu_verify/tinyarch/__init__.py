"""One module per architecture that has a tiny-checkpoint builder (auto-discovered by ``tinyckpt``; no shared registry to edit).

A module defines ``ARCH`` (the alias name: ``tiny://<ARCH>``), ``PROFILE`` (a dict with at least ``source``, the real checkpoint directory)
and ``build(profile, out) -> {"tensors", "bytes", "diffs"}``, using the helpers of ``yunshu_verify.tinyckpt`` (``read_headers``,
``check_against_real``, ``tiny_config``). ``tinyckpt.build_flashnext`` is the reference implementation.
"""
