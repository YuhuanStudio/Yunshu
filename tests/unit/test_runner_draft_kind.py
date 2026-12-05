"""BatchRunner.draft_kind names the drafter actually attached ("none" without one), not the constructor's default."""

from yunshu_engine.batch_runner import BatchRunner


def test_draft_kind_is_none_without_a_drafter():
    assert BatchRunner(model=None, processor=None).draft_kind == "none"
    assert (
        BatchRunner(model=None, processor=None, draft_kind="dflash").draft_kind
        == "none"
    )


def test_draft_kind_follows_the_attached_drafter():
    assert (
        BatchRunner(
            model=None, processor=None, drafter=object(), draft_kind="dflash"
        ).draft_kind
        == "dflash"
    )
    assert BatchRunner(model=None, processor=None, drafter=object()).draft_kind == "mtp"
