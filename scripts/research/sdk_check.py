"""Images, files and the reasoning split through the official SDKs on a real model (B-165, B-166, B-415).

Usage: sdk_check.py MODEL_DIR [MODEL_DIR ...]. One server per model; every check prints PASS or
FAIL with what came back; exit 1 when any fails."""

import base64
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.request

PORT = 18993
BASE = f"http://127.0.0.1:{PORT}"
WEATHER = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
}


def png(side=96):
    from PIL import Image

    out = io.BytesIO()
    Image.new("RGB", (side, side), (200, 30, 30)).save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


def pdf(text="The secret word is banana."):
    """A one-page PDF with ``text``, offsets computed."""
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, at = "%PDF-1.4\n", []
    for n, body in enumerate(objects, 1):
        at.append(len(out))
        out += f"{n} 0 obj\n{body}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{a:010d} 00000 n \n" for a in at)
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF"
    )
    return base64.b64encode(out.encode()).decode()


def no_tags(text):
    assert not any(t in (text or "") for t in ("<think", "</think", "[THINK]")), text


def checks(oa, an, model):
    """``(name, callable)`` pairs; a callable returns what to print, or raises."""
    ask = [{"role": "user", "content": "Say hello in one word."}]
    image = f"data:image/png;base64,{png()}"
    think = {"extra_body": {"enable_thinking": True}}

    def chat():
        r = oa.chat.completions.create(
            model=model, messages=ask, max_tokens=300, **think
        )
        no_tags(r.choices[0].message.content)
        return r.choices[0].finish_reason

    def chat_stream():
        text = thought = ""
        for c in oa.chat.completions.create(
            model=model, messages=ask, max_tokens=300, stream=True, **think
        ):
            if c.choices:
                d = c.choices[0].delta
                text += d.content or ""
                thought += getattr(d, "reasoning_content", None) or ""
        no_tags(text)
        no_tags(thought)
        return f"content {len(text)} chars, reasoning {len(thought)} chars"

    def chat_tool():
        r = oa.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Weather in Paris?"}],
            tools=[
                {
                    "type": "function",
                    "function": {"name": "weather", "parameters": WEATHER},
                }
            ],
            tool_choice="required",
            max_tokens=200,
        )
        [call] = r.choices[0].message.tool_calls
        return json.loads(call.function.arguments)

    def responses():
        r = oa.responses.create(model=model, input="Say hello.", max_output_tokens=300)
        no_tags(r.output_text)
        return r.status

    def responses_stream():
        seen = [
            e.type
            for e in oa.responses.create(
                model=model, input="Say hello.", max_output_tokens=300, stream=True
            )
        ]
        assert seen[-1] in ("response.completed", "response.incomplete"), seen[-3:]
        return f"{len(seen)} events"

    def responses_file(kind):
        part = (
            {"type": "input_image", "image_url": image}
            if kind == "image"
            else {
                "type": "input_file",
                "filename": "a.pdf",
                "file_data": f"data:application/pdf;base64,{pdf()}",
            }
        )
        question = "Which color?" if kind == "image" else "What is the secret word?"
        r = oa.responses.create(
            model=model,
            input=[
                {
                    "role": "user",
                    "content": [part, {"type": "input_text", "text": question}],
                }
            ],
            max_output_tokens=300,
        )
        return r.output_text[:80]

    def messages(kind):
        if kind == "image":
            source = {"type": "base64", "media_type": "image/png", "data": png()}
            part, question = {"type": "image", "source": source}, "Which color?"
        else:
            source = {"type": "base64", "media_type": "application/pdf", "data": pdf()}
            part, question = (
                {"type": "document", "source": source},
                "What is the secret word?",
            )
        content = [part, {"type": "text", "text": question}]
        with an.messages.stream(
            model=model, max_tokens=300, messages=[{"role": "user", "content": content}]
        ) as s:
            m = s.get_final_message()
        counted = an.messages.count_tokens(
            model=model, messages=[{"role": "user", "content": content}]
        ).input_tokens
        said = "".join(b.text for b in m.content if b.type == "text")
        no_tags(said)
        return f"count {counted}, prompt {m.usage.input_tokens}: {said[:60]!r}"

    def completion():
        return (
            oa.completions.create(model=model, prompt="1, 2, 3,", max_tokens=8)
            .choices[0]
            .text
        )

    def models():
        return [m.id for m in oa.models.list().data]

    return [
        ("chat", chat),
        ("chat stream", chat_stream),
        ("chat forced tool", chat_tool),
        ("responses", responses),
        ("responses stream", responses_stream),
        ("responses image", lambda: responses_file("image")),
        ("responses pdf", lambda: responses_file("pdf")),
        ("messages image", lambda: messages("image")),
        ("messages pdf", lambda: messages("pdf")),
        ("completions", completion),
        ("models", models),
    ]


def run_model(path):
    import anthropic
    import openai

    home = tempfile.mkdtemp()
    log = os.path.join(home, "server.log")
    env = {**os.environ, "YUNSHU_MODEL": path, "PYTHONPATH": "python", "HOME": home}
    with open(log, "w") as sink:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "--app-dir", "python",
             "yunshu_gateway.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
            env=env, stdout=sink, stderr=subprocess.STDOUT,
        )  # fmt: skip
    try:
        name = None
        for _ in range(300):
            if server.poll() is not None:
                break
            try:
                with urllib.request.urlopen(BASE + "/v1/models", timeout=2) as r:
                    name = json.load(r)["data"][0]["id"]
                break
            except OSError:
                time.sleep(1)
        if name is None:
            with open(log) as f:
                print(f"FAIL server did not start\n{f.read()[-3000:]}")
            return 1
        oa = openai.OpenAI(
            base_url=BASE + "/v1", api_key="x", max_retries=0, timeout=300
        )
        an = anthropic.Anthropic(base_url=BASE, api_key="x", max_retries=0, timeout=300)
        failed = 0
        for label, check in checks(oa, an, name):
            try:
                print(f"PASS {name} {label}: {check()}", flush=True)
            except Exception:
                failed += 1
                print(
                    f"FAIL {name} {label}: {traceback.format_exc()[-600:]}", flush=True
                )
        return 1 if failed else 0
    finally:
        server.kill()
        server.wait()


def main():
    return max(run_model(p) for p in sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
