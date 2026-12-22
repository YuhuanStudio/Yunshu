"""One spoken question to the converted Fish Thinker on a throwaway server, then three more turns of the same
conversation: the short check before the long runs. Nonzero exit on an error, a wrong answer, or no prefix reuse."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--src", default=str(HERE.parents[1] / "python"))
    args = parser.parse_args()

    import httpx
    from covaudit_session import Srv
    from fish_thinker_run import QUESTIONS, ask, load_wav, right, user_turn

    speech = load_wav(args.clip)
    question, words = QUESTIONS["en"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    home = Path(tempfile.mkdtemp(prefix="voice-", dir=args.scratch))
    srv = Srv(str(args.model), args.src, home, home / "server.log", [])
    try:
        srv.wait_ready()
        with httpx.Client(timeout=600) as client:
            # A checkpoint lies on a 64-token step and never inside a clip, so a short first turn may store
            # nothing: the fourth turn is the one that has to find the history.
            past, turns = [], []
            for asked in (
                question,
                "And which day was it?",
                "Say that day again.",
                "Thanks. Which day?",
            ):
                row = ask(client, srv.url, srv.model_id, speech, asked, 512, past)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                turns.append(row)
                past += [
                    user_turn(speech, asked),
                    {"role": "assistant", "content": row["answer"]},
                ]
    finally:
        srv.kill()
        args.out.with_suffix(".log").write_bytes(
            (home / "server.log").read_bytes()[-200_000:]
        )
    args.out.write_text(json.dumps(turns, ensure_ascii=False, indent=1))
    if not right(turns[0]["answer"], words):
        raise SystemExit(f"wrong answer: {turns[0]['answer']!r}")
    # the third turn's generation prompt held a thinking opener the history drops, so the fourth is the first
    # that must find a checkpoint: the one the third stored before that point
    if turns[3]["cached_tokens"] < turns[0]["prompt_tokens"]:
        raise SystemExit(f"the fourth turn reused {turns[3]['cached_tokens']} tokens")


if __name__ == "__main__":
    main()
