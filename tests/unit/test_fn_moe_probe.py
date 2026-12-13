from types import SimpleNamespace

from scripts.research.fn_moe_probe import describe, summarize


class Block(dict):
    def __init__(self, switch, **kw):
        super().__init__(
            switch_mlp=switch
        ) if switch is not None else super().__init__()
        self.__dict__.update(kw)
        self.switch_mlp = switch


def test_summary_groups_blocks_and_marks_declines():
    gp = SimpleNamespace(bits=2, group_size=64, mode="affine")
    sw = Block(None)
    sw["gate_proj"] = gp
    blocks = [Block(sw, training=False, top_k=10), Block(sw, training=False, top_k=10)]
    got = summarize(blocks, lambda b: None)
    assert sum(got.values()) == 2 and len(got) == 1
    assert describe(blocks[0])[-1] == (2, 64, "affine")
