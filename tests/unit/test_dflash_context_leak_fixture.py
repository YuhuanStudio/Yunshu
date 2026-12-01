"""A module that prepares a DFlash drafter leaves no class patch behind (the autouse module fixture in conftest.py)."""

import pytest

from yunshu_engine.arch.qwen35 import dflash_context
from yunshu_engine.kernels.patching import PatchSet


class _LM:
    def speculative_argmax_from_hidden(self, *a, **k):  # the hook's precondition
        return None


@pytest.fixture(scope="module")
def installed_in_this_module():
    dflash_context.install(_LM())
    assert hasattr(_LM, "speculative_verify_dflash_hidden")
    return True


def test_a_module_can_install_the_context_patch(installed_in_this_module):
    assert dflash_context._STATE["installed"]


def test_uninstall_leaves_no_class_patch():
    dflash_context.install(_LM())
    dflash_context.uninstall()
    assert not hasattr(_LM, "speculative_verify_dflash_hidden")
    assert not dflash_context._STATE["installed"]


def test_restoring_an_attribute_that_is_only_inherited_does_not_raise():
    """Another set's patch on a base class made ``hasattr`` true on the child; the record of the child has nothing to delete."""

    class Base:
        def hook(self):
            return 1

    class Child(Base):
        pass

    ps = PatchSet()
    ps.setattr(Child, "hook", lambda self: 2)
    del Child.hook  # something else already removed the child's own attribute
    ps.restore()  # used to raise AttributeError from delattr
    assert Child().hook() == 1
