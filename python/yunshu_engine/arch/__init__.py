"""Architecture packages (modularization v2): one package per model architecture.

Each package holds a ``MANIFEST`` (data: which features the architecture supports, with a reason when it does
not), later its block composition and weight mapping. ``arch.registry`` maps a config ``model_type`` to a
package and imports it lazily. Nothing in the engine reads this package yet (A1: skeleton only).
"""
