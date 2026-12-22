"""One spoken question to the converted Fish Thinker on a throwaway server, then the same conversation's second
turn: the short check before the long runs. Nonzero exit on an error, a wrong answer, or no prefix reuse."""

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
            first = ask(client, srv.url, srv.model_id, speech, question, 512)
            print(json.dumps(first, ensure_ascii=False), flush=True)
            past = [
                user_turn(speech, question),
                {"role": "assistant", "content": first["answer"]},
            ]
            second = ask(
                client,
                srv.url,
                srv.model_id,
                speech,
                "And which day was it?",
                512,
                past,
            )
            print(json.dumps(second, ensure_ascii=False), flush=True)
    finally:
        srv.kill()
        args.out.with_suffix(".log").write_bytes(
            (home / "server.log").read_bytes()[-200_000:]
        )
    args.out.write_text(json.dumps([first, second], ensure_ascii=False, indent=1))
    if not right(first["answer"], words):
        raise SystemExit(f"wrong answer: {first['answer']!r}")
    if second["cached_tokens"] < 100:
        raise SystemExit(f"the second turn reused {second['cached_tokens']} tokens")


if __name__ == "__main__":
    main()
