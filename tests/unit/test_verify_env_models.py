import pytest

from yunshu_verify.session import expand_env


def test_models_placeholder_names_the_checkpoint_directory_in_the_model_dirs(tmp_path):
    (tmp_path / "assist-bf16").mkdir()
    out = expand_env({"A": "${models:assist-bf16}", "B": "x"}, str(tmp_path))
    assert out == {"A": str(tmp_path / "assist-bf16"), "B": "x"}


def test_a_missing_models_directory_is_an_error_not_a_literal(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope"):
        expand_env({"A": "${models:nope}"}, str(tmp_path))
