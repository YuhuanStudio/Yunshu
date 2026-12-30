"""Images, files and the reasoning split through the official SDKs on a real model (B-165, B-166, B-415).

Usage: sdk_check.py MODEL_DIR [MODEL_DIR ...]. One server per model; every check prints PASS or
FAIL with what came back; exit 1 when any fails."""

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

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
        u = m.usage
        prompt = u.input_tokens + (u.cache_read_input_tokens or 0)
        prompt += u.cache_creation_input_tokens or 0
        return f"count {counted}, prompt {prompt}: {said[:60]!r}"

    def completion():
        return (
            oa.completions.create(model=model, prompt="1, 2, 3,", max_tokens=8)
            .choices[0]
            .text
        )

    def models():
        one = oa.models.retrieve(model).id
        return [m.id for m in oa.models.list().data], one, len(an.models.list().data)

    def stored_chat():
        r = oa.chat.completions.create(
            model=model, messages=ask, max_tokens=8, store=True
        )
        got = oa.chat.completions.retrieve(r.id).id
        assert got == r.id and oa.chat.completions.messages.list(r.id).data
        return oa.chat.completions.delete(r.id).deleted

    def stored_response():
        r = oa.responses.create(
            model=model, input="Say hi.", max_output_tokens=16, store=True
        )
        assert oa.responses.retrieve(r.id).id == r.id
        items = oa.responses.input_items.list(r.id).data
        more = oa.responses.create(
            model=model, input="Again.", previous_response_id=r.id, max_output_tokens=16
        )
        oa.responses.delete(r.id)
        return f"{len(items)} input items, chained {more.status}"

    def conversation():
        c = oa.conversations.create(
            items=[{"type": "message", "role": "user", "content": "Remember: blue."}]
        )
        r = oa.responses.create(
            model=model, input="Which color?", conversation=c.id, max_output_tokens=300
        )
        n = len(oa.conversations.items.list(c.id).data)
        oa.conversations.delete(c.id)
        assert n >= 3, n
        return f"{n} items: {r.output_text[:40]!r}"

    def files():
        f = oa.files.create(file=("a.txt", b"hello"), purpose="user_data")
        assert oa.files.content(f.id).read() == b"hello"
        assert f.id in [x.id for x in oa.files.list().data]
        return oa.files.delete(f.id).deleted

    def message_batch():
        b = an.messages.batches.create(
            requests=[
                {
                    "custom_id": "a",
                    "params": {"model": model, "max_tokens": 8, "messages": ask},
                }
            ]
        )
        for _ in range(120):
            if an.messages.batches.retrieve(b.id).processing_status == "ended":
                break
            time.sleep(1)
        [row] = list(an.messages.batches.results(b.id))
        return row.result.type

    def lmstudio(stream):
        req = urllib.request.Request(
            BASE + "/api/v1/chat",
            json.dumps({"model": model, "input": "Say hello.", "stream": stream,
                        "max_output_tokens": 64}).encode(),
            {"content-type": "application/json"},
        )  # fmt: skip
        with urllib.request.urlopen(req, timeout=300) as r:
            raw = r.read().decode()
        if stream:
            assert "event: chat.start" in raw and "event: chat.end" in raw, raw[-300:]
            return f"{raw.count('event: ')} events"
        return json.loads(raw)["stats"]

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
        ("stored chat", stored_chat),
        ("stored response", stored_response),
        ("conversation", conversation),
        ("files", files),
        ("message batch", message_batch),
        ("lmstudio chat", lambda: lmstudio(False)),
        ("lmstudio chat stream", lambda: lmstudio(True)),
    ]


def embedding_checks(oa, model):
    def one():
        r = oa.embeddings.create(model=model, input=["a cat", "a dog"])
        return len(r.data), len(r.data[0].embedding), r.usage.prompt_tokens

    def chat_refused():
        import openai

        try:
            oa.chat.completions.create(
                model=model, messages=[{"role": "user", "content": "x"}]
            )
        except openai.BadRequestError as e:
            return str(e)[:100]
        raise AssertionError("an embedding model answered a chat request")

    return [("embeddings", one), ("chat refused", chat_refused)]


SPOKEN = os.path.join(tempfile.gettempdir(), "yunshu_sdk_check_speech.wav")


def batch_check(oa, model):
    line = {
        "custom_id": "a",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": model,
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 8,
        },
    }
    f = oa.files.create(
        file=("in.jsonl", (json.dumps(line) + "\n").encode()), purpose="batch"
    )
    b = oa.batches.create(
        input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h"
    )
    for _ in range(180):
        b = oa.batches.retrieve(b.id)
        if b.status in ("completed", "failed", "expired", "cancelled"):
            break
        time.sleep(1)
    assert b.status == "completed", (b.status, b.errors)
    [row] = oa.files.content(b.output_file_id).text.strip().splitlines()
    return json.loads(row)["response"]["status_code"]


def realtime_check(oa, model):
    with oa.realtime.connect(model=model) as conn:
        conn.session.update(session={"type": "realtime", "output_modalities": ["text"]})
        conn.conversation.item.create(
            item={
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Say hello."}],
            }
        )
        conn.response.create()
        text = ""
        for event in conn:
            if event.type == "response.output_text.delta":
                text += event.delta
            elif event.type == "error":
                raise AssertionError(event.error)
            elif event.type == "response.done":
                return f"{event.response.status}: {text[:40]!r}"


def speech_checks(oa, model):
    def speech(**extra):
        r = oa.audio.speech.create(
            model=model, voice="alloy", input="The secret word is banana.", **extra
        )
        data = r.read()
        assert len(data) > 1000, len(data)
        return data

    def default_format():
        data = speech()
        return f"{len(data)} bytes, starts {data[:4]!r}"

    def wav():
        data = speech(response_format="wav")
        assert data[:4] == b"RIFF", data[:8]
        with open(SPOKEN, "wb") as f:
            f.write(data)
        return f"{len(data)} bytes"

    def mp3():
        return f"starts {speech(response_format='mp3')[:4]!r}"

    return [
        ("speech default", default_format),
        ("speech wav", wav),
        ("speech mp3", mp3),
    ]


def transcription_checks(oa, model):
    def transcribe(**extra):
        with open(SPOKEN, "rb") as f:
            return oa.audio.transcriptions.create(model=model, file=f, **extra)

    def plain():
        text = transcribe().text
        assert "banana" in text.lower(), text
        return repr(text)

    def verbose():
        r = transcribe(response_format="verbose_json")
        return f"{r.duration}s, {len(r.segments or [])} segments"

    def streamed():
        kinds = [e.type for e in transcribe(stream=True)]
        assert kinds[-1] == "transcript.text.done", kinds
        return f"{len(kinds)} events"

    return [
        ("transcription", plain),
        ("transcription verbose", verbose),
        ("transcription stream", streamed),
    ]


def image_checks(oa, model):
    def generate():
        r = oa.images.generate(
            model=model,
            prompt="a red circle",
            size="256x256",
            extra_body={"num_inference_steps": 2},
        )
        raw = base64.b64decode(r.data[0].b64_json)
        from PIL import Image

        return Image.open(io.BytesIO(raw)).size

    return [("image generation", generate)]


def ocr_checks(oa, an, model):
    """An OCR model asked for text answers 400 on every generation route, never 500."""
    import anthropic
    import openai

    ask = [{"role": "user", "content": "x"}]

    def refused(call, errors):
        def check():
            try:
                call()
            except errors as e:
                return str(e)[:90]
            raise AssertionError("answered")

        return check

    bad = openai.BadRequestError
    return [
        (
            "chat refused",
            refused(lambda: oa.chat.completions.create(model=model, messages=ask), bad),
        ),
        (
            "completions refused",
            refused(lambda: oa.completions.create(model=model, prompt="x"), bad),
        ),
        (
            "responses refused",
            refused(lambda: oa.responses.create(model=model, input="x"), bad),
        ),
        (
            "messages refused",
            refused(
                lambda: an.messages.create(model=model, messages=ask, max_tokens=4),
                anthropic.BadRequestError,
            ),
        ),
    ]


def checks_for(oa, an, name):
    """The check set of the model served as ``name``."""
    if "Embedding" in name:
        return embedding_checks(oa, name)
    if "Kokoro" in name:
        return speech_checks(oa, name)
    if "ASR" in name:
        return transcription_checks(oa, name)
    if "Image" in name:
        return image_checks(oa, name)
    if "OCR" in name:
        return ocr_checks(oa, an, name)
    return [
        *checks(oa, an, name),
        ("batch", lambda: batch_check(oa, name)),
        ("realtime text", lambda: realtime_check(oa, name)),
    ]


def run_model(path):
    import anthropic
    import openai

    home = tempfile.mkdtemp()
    log = os.path.join(home, "server.log")
    env = {
        **_hermetic.scrub()[0],
        "YUNSHU_MODEL": path,
        "PYTHONPATH": "python",
        "HOME": home,
    }
    with open(log, "w") as sink:
        server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "--app-dir", "python",
             "yunshu_gateway.main:app", "--host", "127.0.0.1", "--port", str(PORT)],
            env=_hermetic.server_env(declared=env), stdout=sink, stderr=subprocess.STDOUT,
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
        for label, check in checks_for(oa, an, name):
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
