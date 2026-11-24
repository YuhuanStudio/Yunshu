"""Prefix-cache disk helpers: shared disk budget, checkpoint fingerprint and cache GC.

Importing this package stays light (no mlx, numpy): the gateway and the CLI import
``disk_budget`` at startup.
"""
