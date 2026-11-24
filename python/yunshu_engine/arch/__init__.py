"""Architecture packages (modularization v2): one package per model architecture.

Each package holds a ``MANIFEST`` (data: which features the architecture supports, with a reason when it does
not), later its block composition and weight mapping. ``arch.registry`` maps a config ``model_type`` to a
package and imports it lazily. The engine reads it: ``registry`` resolves a model to its package and adapter (the
adapter order is ``registry.ADAPTER_ORDER``), ``plan_build`` builds the per-layer plan, and ``adapter`` holds the
family data that ``round_driver/composed.py`` runs.
"""
