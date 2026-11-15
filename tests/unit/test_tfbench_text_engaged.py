"""A text-only model runs on the round driver and prints the same runner line as a vision model: the
engaged mode is read from it, and a log without one is no evidence."""

from scripts.research.tfbench import engaged_spec_mode


def test_text_model_runner_line_gives_the_mode():
    line = "INFO VLM batch runner: rows=8 draft=off block=1\n"
    assert engaged_spec_mode("yunshu", line) == "off"


def test_vlm_runner_line_wins_and_no_evidence_stays_none():
    vlm = "INFO VLM batch runner: rows=8 draft=mtp block=2\n"
    assert engaged_spec_mode("yunshu", vlm) == "mtp"
    assert engaged_spec_mode("yunshu", "nothing here\n") is None
