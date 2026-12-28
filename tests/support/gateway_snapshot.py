"""Comparable public chat output shared by CPU and Metal gateway identity tests."""

from tests.support.cpu_serve import logprob_rows


def snapshot(resp):
    """Everything a client can compare: text, finish, per-token bytes / logprob / top-k."""
    body = resp.json()["choices"][0]
    rows = [
        (
            e["bytes"],
            e["logprob"],
            [(t["bytes"], t["logprob"]) for t in e["top_logprobs"]],
        )
        for e in logprob_rows(resp)
    ]
    return body["message"]["content"], body["finish_reason"], rows
