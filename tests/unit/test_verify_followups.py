"""Fallback ownership is checked even when both arms take the same fallback."""

from yunshu_verify import followups


def test_unlisted_engaged_fallback_fails_saved_verdict_completeness():
    verdict = {
        "stages": [
            {
                "numbers": {
                    "kernel_fallbacks": {"base": ["unlisted"], "cand": ["unlisted"]}
                }
            }
        ]
    }
    report = followups.report(verdict)
    assert report["status"] == "FAIL"
    assert report["unowned"] == ["unlisted"]


def test_owned_fallback_and_review_dispositions_require_reason_and_owner():
    rows = followups.load()
    assert rows
    assert all(
        r["owner"]
        and r["reason"]
        and r["status"] in {"resolved", "retained", "dropped"}
        for r in rows
    )
    verdict = {
        "stages": [
            {"numbers": {"kernel_fallbacks": {"cand": ["ragged_attention_dtype"]}}}
        ]
    }
    assert followups.report(verdict)["status"] == "PASS"
    assert followups.report(verdict)["followups"]


def test_cli_reports_and_rejects_unowned_saved_fallback(tmp_path, capsys):
    import json

    from yunshu_verify.cli_parser import main

    path = tmp_path / "verdict.json"
    path.write_text(
        json.dumps(
            {"stages": [{"numbers": {"kernel_fallbacks": {"cand": ["unknown"]}}}]}
        )
    )
    assert main(["followups", "--verdict", str(path)]) == 1
    assert json.loads(capsys.readouterr().out)["unowned"] == ["unknown"]
