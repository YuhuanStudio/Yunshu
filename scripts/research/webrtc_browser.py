"""A real Chromium calls ``/v1/realtime/calls`` of a test server with no model (B-157).

    python scripts/research/webrtc_browser.py <address> <port>

The page offers a data channel and an audio track (an oscillator: no microphone, so plain http on a LAN address
works), and waits for ``session.created`` and ``session.updated``. The server side must receive audio. Exits nonzero
otherwise. Nothing listens beyond ``address``.
"""

from __future__ import annotations

import sys as _hermetic_sys
from pathlib import Path as _HermeticPath

# Load this tool without changing the engine tree selected by PYTHONPATH.
_hermetic_sys.path.insert(
    0, str(_HermeticPath(__file__).resolve().parents[2] / "python")
)
from yunshu_verify import hermetic as _hermetic  # noqa: E402

_hermetic_sys.path.pop(0)

import asyncio
import sys
import threading

PAGE = """<!doctype html><meta charset=utf-8><title>webrtc</title><script>
async function call() {
  const pc = new RTCPeerConnection({iceServers: []});
  const channel = pc.createDataChannel("oai-events");
  console.log("page runs");
  const audio = new AudioContext(), tone = audio.createOscillator(), out = audio.createMediaStreamDestination();
  tone.connect(out); tone.start(); await audio.resume();
  pc.addTrack(out.stream.getAudioTracks()[0], out.stream);
  let remote = 0; pc.ontrack = () => remote++;
  const seen = [];
  const done = new Promise((resolve, reject) => {
    setTimeout(() => reject(new Error("timeout " + seen.join() + " ice=" + pc.iceConnectionState
      + " dtls=" + pc.connectionState + " channel=" + channel.readyState)), 20000);
    channel.onmessage = (m) => {
      const event = JSON.parse(m.data); seen.push(event.type);
      if (event.type === "session.created")
        channel.send(JSON.stringify({type: "session.update", session: {instructions: "from the browser"}}));
      if (event.type === "session.updated") resolve();
    };
  });
  console.log("audio ready " + audio.state);
  await pc.setLocalDescription(await pc.createOffer());
  console.log("offer set, gathering " + pc.iceGatheringState);
  await new Promise((r) => pc.iceGatheringState === "complete" ? r()
    : pc.onicegatheringstatechange = () => pc.iceGatheringState === "complete" && r());
  console.log("gathered");
  const form = new FormData();
  form.set("sdp", pc.localDescription.sdp);
  form.set("session", JSON.stringify({type: "realtime", model: "local", output_modalities: ["text"],
    audio: {input: {turn_detection: null}}}));
  const reply = await fetch("/v1/realtime/calls", {method: "POST", body: form});
  const sdp = await reply.text();
  if (!reply.ok) throw new Error(reply.status + " " + sdp);
  console.log("answered " + reply.status);
  await pc.setRemoteDescription({type: "answer", sdp});
  console.log("answer set");
  await done;
  await new Promise((r) => setTimeout(r, 1500));  // let the tone reach the server
  const offered = pc.localDescription.sdp.split("\\r\\n").filter((l) => l.startsWith("a=candidate")).map((l) => l.split(" ")[4]);
  return {events: seen.join(), remote, offered: offered.join(), state: pc.connectionState};
}
</script>"""


def main(argv: list[str]) -> int:
    _hermetic.scrub(in_place=True)
    if len(argv) != 2 or not 18990 <= int(argv[1]) <= 18999:
        print(__doc__)
        return 2
    address, port = argv[0], int(argv[1])

    import uvicorn
    from fastapi import FastAPI
    from fastapi.responses import HTMLResponse
    from playwright.sync_api import sync_playwright
    from tests.support.gateway_registry import registry

    from yunshu_gateway.realtime import webrtc as rtc

    app = FastAPI()
    app.state.registry = registry()
    app.include_router(rtc.router)
    heard: list[int] = []

    @app.get("/")
    def page() -> HTMLResponse:
        return HTMLResponse(PAGE)

    @app.get("/heard")
    async def audio_received() -> dict:
        sizes = [
            len(s.session._audio_buffer)
            for _, _, sockets in rtc._calls.values()
            for s in sockets
        ]
        heard.extend(sizes)
        return {"bytes": sum(sizes)}

    server = uvicorn.Server(
        uvicorn.Config(app, host=address, port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        for _ in range(100):
            if server.started:
                break
            asyncio.run(asyncio.sleep(0.1))
        with sync_playwright() as p:
            # the full build: chromium-headless-shell 159 never returns from setLocalDescription here
            browser = p.chromium.launch(
                channel="chromium",
                args=[
                    "--autoplay-policy=no-user-gesture-required",
                ],
            )
            print("browser up", flush=True)
            tab = browser.new_page()
            # each step of the call, so a hang says where
            tab.on("console", lambda m: print(f"page: {m.text}", flush=True))
            tab.goto(f"http://{address}:{port}/")
            result = tab.evaluate(
                "Promise.race([call(), new Promise((_, no) => setTimeout("
                "() => no(new Error('the call did not finish in 40 s')), 40000))])"
            )
            received = tab.evaluate("fetch('/heard').then(r => r.json())")["bytes"]
            browser.close()
        ok = (
            "session.updated" in result["events"]
            and result["remote"] >= 1
            and received > 0
        )
        print(f"{'PASS' if ok else 'FAIL'} {address}: {result} server_audio={received}")
        return 0 if ok else 1
    except Exception as exc:  # noqa: BLE001 - report, then fail
        print(f"FAIL {address}: {type(exc).__name__}: {str(exc)[:300]}")
        return 1
    finally:
        server.should_exit = True
        thread.join(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
