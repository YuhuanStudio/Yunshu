"""The ``yunshu top`` screen: view state, key handling and a pure ``render(snapshot, state, width, height)``.

Frames are built as plain ``rich.text.Text`` lines with fixed columns, so an 80-column terminal, a pipe and
a snapshot test all get the same layout. Colour only decorates: every state is also readable without it
(selection ``>``, sort arrow, ``!`` on errors, ascii bars when the terminal cannot draw blocks).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rich.text import Text

from . import top_data

SPARK_UNICODE = "▁▂▃▄▅▆▇█"
SPARK_ASCII = "_.-=+*#%"
KEYS_HELP = (
    "q quit  s sort  r rev  / filter  p pause  j/k pick  enter detail  e errs  ? help"
)


@dataclass
class ViewState:
    sort: str = "age"
    reverse: bool = True
    filter: str = ""
    paused: bool = False
    selected: str | None = None  # request id
    detail: bool = False
    show_errors: bool = True
    help: bool = False
    typing: bool = False  # the filter prompt has the keyboard
    quit: bool = False
    ascii: bool = False
    _order: list[str] = field(default_factory=list)  # request ids as last drawn

    def handle_key(self, key: str) -> None:
        """One key (``"up"`` / ``"down"`` / ``"enter"`` / ``"esc"`` / ``"backspace"`` or a character)."""
        if self.typing:
            if key in ("enter", "esc"):
                self.typing = False
                if key == "esc":
                    self.filter = ""
            elif key == "backspace":
                self.filter = self.filter[:-1]
            elif len(key) == 1 and key.isprintable():
                self.filter += key
            return
        if key == "esc":
            self.detail = self.help = False
        elif key in ("q", "ctrl-c"):
            self.quit = True
        elif key == "?":
            self.help = not self.help
        elif key == "p":
            self.paused = not self.paused
        elif key == "s":
            names = list(top_data.SORTS)
            self.sort = names[(names.index(self.sort) + 1) % len(names)]
        elif key == "r":
            self.reverse = not self.reverse
        elif key == "e":
            self.show_errors = not self.show_errors
        elif key == "/":
            self.typing = True
        elif key in ("down", "j"):
            self._move(1)
        elif key in ("up", "k"):
            self._move(-1)
        elif key == "enter" and self.selected is not None:
            self.detail = not self.detail

    def _move(self, step: int) -> None:
        if not self._order:
            self.selected = None
            return
        i = self._order.index(self.selected) if self.selected in self._order else -1
        self.selected = self._order[max(0, min(len(self._order) - 1, i + step))]


# -- formatting ---------------------------------------------------------------


def _dash(v: Any) -> str:
    return "-" if v is None else str(v)


def human_tokens(n: Any) -> str:
    if n is None:
        return "-"
    n = float(n)
    return f"{n / 1000:.1f}k" if n >= 10000 else f"{int(n)}"


def human_bytes(n: Any) -> str:
    if n is None:
        return "-"
    n = float(n)
    for unit in ("B", "K", "M", "G"):
        if abs(n) < 1024 or unit == "G":
            return f"{n:.0f}{unit}" if unit in "BK" else f"{n:.1f}{unit}"
        n /= 1024
    return "-"


def human_secs(s: Any) -> str:
    if s is None:
        return "-"
    s = float(s)
    if s < 60:
        return f"{s:.1f}s" if s < 10 else f"{s:.0f}s"
    if s < 3600:
        return f"{int(s // 60)}m{int(s % 60):02d}s"
    return f"{int(s // 3600)}h{int((s % 3600) // 60):02d}m"


def human_ms(ms: Any) -> str:
    if ms is None:
        return "-"
    ms = float(ms)
    return f"{ms:.0f}ms" if ms < 1000 else f"{ms / 1000:.2f}s"


def pct(v: Any) -> str:
    return "-" if v is None else f"{v * 100:.0f}%"


def fit(s: Any, n: int, *, right: bool = False, ascii_: bool = False) -> str:
    text = _dash(s)
    if len(text) > n:
        text = text[: max(0, n - 1)] + ("~" if ascii_ else "…")
    return text.rjust(n) if right else text.ljust(n)


def sparkline(values: list[float], width: int, ascii_: bool) -> str:
    chars = SPARK_ASCII if ascii_ else SPARK_UNICODE
    vals = values[-width:]
    if not vals:
        return ""
    top = max(vals)
    if top <= 0:
        return (chars[0] * len(vals)).rjust(width)
    out = "".join(
        chars[min(len(chars) - 1, int(v / top * (len(chars) - 1) + 0.5))] for v in vals
    )
    return out.rjust(width)


def bar(frac: float | None, width: int, ascii_: bool) -> str:
    full, empty = ("#", "-") if ascii_ else ("█", "░")
    if frac is None:
        return "[" + "?" * width + "]"
    n = max(0, min(width, int(round(frac * width))))
    return "[" + full * n + empty * (width - n) + "]"


def _gb(b: Any) -> str:
    """Bytes as ``41G`` / ``3.0G`` (binary GB); ``-`` when unknown."""
    if b is None:
        return "-"
    v = b / 2**30
    return f"{v:.1f}G" if v < 10 else f"{v:.0f}G"


# -- sections -----------------------------------------------------------------


def _header(snap: top_data.Snapshot, st: ViewState, width: int) -> Text:
    s = snap.status or {}
    t = Text()
    t.append("yunshu top", style="bold")
    t.append(f"  v{s.get('version', '?')}")
    state = s.get("state", "?")
    t.append(f"  {state}", style="green" if state == "running" else "yellow")
    if s.get("serving_paused"):
        t.append("  SERVING PAUSED", style="bold red")
    t.append(f"  up {human_secs(s.get('uptime_s'))}")
    if s.get("observe"):
        t.append("  observe")
    if snap.error:
        t.append(
            "  DISCONNECTED " + snap.error[: max(0, width - len(t.plain) - 16)],
            style="bold red",
        )
    if st.paused:
        t.append("  [PAUSED]", style="bold yellow")
    return t


def _engine(snap: top_data.Snapshot, st: ViewState, width: int) -> list[Text]:
    s = snap.status or {}
    reqs = s.get("requests") or {}
    thr = s.get("throughput") or {}
    cur = snap.series[-1] if snap.series else 0.0
    spark_w = max(8, min(40, width - 44))
    line1 = Text()
    line1.append("Engine  ", style="bold cyan")
    line1.append(f"decode {cur:6.1f} tok/s ")
    line1.append(sparkline(snap.series, spark_w, st.ascii), style="green")
    line1.append(f"  peak {max(snap.series, default=0.0):.0f}")
    line2 = Text(
        f"        active {_dash(reqs.get('active'))} (queued {_dash(reqs.get('queued'))}, "
        f"prefill {_dash(reqs.get('prefill'))}, decode {_dash(reqs.get('decode'))}"
        + (f", waiting {reqs['waiting']}" if reqs.get("waiting") else "")
        + ")  "
        f"prefill {_dash(thr.get('cold_prefill_tps'))} tok/s"
    )
    p50, p95 = top_data.ttft_percentiles(snap.recent, snap.t)
    line3 = Text(
        f"        60s: {_dash(thr.get('requests'))} req, {human_tokens(thr.get('completion_tokens'))} out"
        f"  TTFT p50/p95 {human_ms(p50)}/{human_ms(p95)}"
    )
    thermal = ((snap.host or {}).get("thermal") or {}).get("state")
    if thermal:
        line3.append(f"  thermal {thermal}")
    return [line1, line2, line3]


def _power(snap: top_data.Snapshot, width: int) -> list[Text]:
    """Host power, GPU clock / residency and die temperature (what the one-shot telemetry table showed); an unreadable
    value is ``unknown`` with the sampler's reason, never 0."""
    host = snap.host
    if host is None:
        return []
    tel = host.get("telemetry") or {}

    def num(v, fmt):
        return "unknown" if v is None else fmt.format(v)

    watts = " ".join(
        f"{'SUM' if k == 'reported_domains_sum' else k.upper()} {num(v, '{:.1f}')}W"
        for k, v in (tel.get("watts") or {}).items()
    )
    gpu = tel.get("gpu") or {}
    ratio = gpu.get("active_residency_ratio")
    temp = tel.get("temperature") or {}
    text = (
        f"Power   {watts or 'unknown'}  gpu {num(gpu.get('frequency_mhz'), '{:.0f}')} MHz "
        f"{'unknown' if ratio is None else f'{ratio * 100:.0f}%'}  die {num(temp.get('die_max_c'), '{:.1f}')}C"
    )
    if tel.get("reason"):
        text += f"  ({tel['reason']})"
    return [Text(text[:width], style="dim")]


def _memory(snap: top_data.Snapshot, st: ViewState, width: int) -> list[Text]:
    m = snap.memory
    head = Text("Memory  ", style="bold cyan")
    if m is None:
        head.append("n/a " + snap.unavailable.get("memory", ""))
        return [head]
    total = m.get("total_bytes")
    active = (m.get("mlx") or {}).get("active_bytes")
    frac = active / total if active is not None and total else None
    head.append(bar(frac, 12, st.ascii) + f" MLX {_gb(active)}/{_gb(total)}")
    host = m.get("host") or {}
    swap = host.get("swap_used_gb")
    head.append(f"  pressure {_dash(host.get('pressure_level'))}  swap {_dash(swap)}G")
    foot = (m.get("process") or {}).get("footprint_bytes")
    head.append(f"  rss {_gb(foot)}")
    parts = [
        ("weights", top_data.owner_bytes(m, "weights")),
        ("drafter", top_data.owner_bytes(m, "drafter_weights")),
        ("apc", top_data.owner_bytes(m, "apc_ram")),
        ("warm", top_data.owner_bytes(m, "apc_warm")),
        ("cache", top_data.owner_bytes(m, "mlx_cache")),
        ("other", top_data.owner_bytes(m, "other")),
    ]
    own = Text(
        "        " + "  ".join(f"{k} {_gb(v)}" for k, v in parts if v is not None)
    )
    live = top_data.owner_bytes(m, "live_kv")
    own.append(f"  live KV {_gb(live) if live is not None else 'n/c'}")
    lim = (m.get("limits") or {}).get("apc_max_bytes")
    if lim:
        own.append(f"  APC cap {_gb(lim)}")
    adm = m.get("admission") or {}
    idle = m.get("idle") or {}
    tiers = ", ".join(
        f"{t.get('tier')} {_gb(t.get('used_bytes'))}/{_gb(t.get('cap_bytes'))}"
        for t in m.get("storage_tiers") or []
    )
    third = Text(
        f"        APC disk {tiers or '-'}  admit {adm.get('admit', 0)} hold {adm.get('hold', 0)} "
        f"refuse {adm.get('refuse', 0)}  idle release {idle.get('trims', 0)}"
    )
    if adm.get("refuse"):
        third.stylize("bold red")
    return [head, own, third]


def _apc_spec(snap: top_data.Snapshot) -> Text:
    t = Text("Cache   ", style="bold cyan")
    a = top_data.apc_hit(snap)
    if a["lookup_rate"] is not None:
        t.append(f"APC hit {pct(a['lookup_rate'])} of {a['lookups']} lookups, ")
    t.append(f"cached prompt {pct(a['token_rate'])} (5m)")
    specs = top_data.spec_summary(snap)
    if specs:
        for sp in specs[:2]:
            per = f"{sp['per_round']:.2f}/round " if sp["per_round"] is not None else ""
            t.append(f" | spec {sp['mode']} {per}acc {pct(sp['acceptance'])}")
    else:
        t.append(" | spec off")
    return t


def _models(
    snap: top_data.Snapshot, width: int, st: ViewState, limit: int
) -> list[Text]:
    rows = top_data.model_rows(snap)
    out = [_bar_title(f"MODELS ({len(rows)})", width)]
    idw = max(10, width - 60)
    out.append(
        Text(
            f"  {fit('id', idw)} {fit('kind', 6)} {fit('state', 8)} {fit('weights', 8, right=True)} "
            f"{fit('drafter', 9)} {fit('idle', 7, right=True)} {fit('gpu idle', 8, right=True)}",
            style="dim",
        )
    )
    for r in rows[:limit]:
        flag = "*" if r["pinned"] else " "
        line = Text(
            f"{flag} {fit(r['id'], idw, ascii_=st.ascii)} {fit(r['kind'], 6)} {fit(r['state'], 8)} "
            f"{fit(human_bytes(r['weights_bytes']), 8, right=True)} {fit(r['drafter'], 9)} "
            f"{fit(human_secs(r['idle_s']), 7, right=True)} {fit(pct(r['gpu_idle_fraction']), 8, right=True)}"
        )
        if r["state"] == "error":
            line.stylize("red")
        out.append(line)
    if len(rows) > limit:
        out.append(Text(f"  ... {len(rows) - limit} more", style="dim"))
    return out


def _bar_title(title: str, width: int, extra: str = "") -> Text:
    s = f" {title}"
    if extra:
        s += "  " + extra
    return Text(s.ljust(width)[:width], style="bold reverse")


def _requests(
    snap: top_data.Snapshot, st: ViewState, width: int, limit: int | None
) -> list[Text]:
    all_rows = top_data.request_rows(snap.status)
    rows = top_data.sort_rows(
        top_data.filter_rows(all_rows, st.filter), st.sort, st.reverse
    )
    st._order = [r["id"] for r in rows]
    if st.selected not in st._order:
        st.selected = None
    extra = f"sort: {st.sort} ({'desc' if st.reverse else 'asc'})"
    if st.filter or st.typing:
        extra += f"  filter /{st.filter}{'_' if st.typing else ''}/"
    out = [_bar_title(f"REQUESTS ({len(rows)}/{len(all_rows)})", width, extra)]
    wide = width >= 110
    fixed = 2 + 11 + 6 + 6 + 5 + 6 + 6 + 6 + 8 + (11 if wide else 0)
    spare = width - fixed
    idw = 8 if spare < 30 else 14
    mw = max(6, spare - idw - 1)
    hdr = (
        f"  {fit('id', idw)} {fit('model', mw)} {fit('stage', 11)} {fit('prompt', 6, right=True)} "
        f"{fit('cached', 6, right=True)} {fit('gen', 5, right=True)} {fit('tok/s', 6, right=True)} "
        f"{fit('ttft', 6, right=True)} {fit('age', 6, right=True)}"
        + (f" {fit('path', 10)}" if wide else "")
    )
    out.append(Text(hdr[:width], style="dim"))
    if not rows:
        out.append(Text("  idle" if not all_rows else "  (no match)", style="dim"))
        return out
    start = 0
    if limit is not None and len(rows) > limit:
        sel_i = st._order.index(st.selected) if st.selected in st._order else 0
        start = max(0, min(len(rows) - limit, sel_i - limit // 2))
        rows = rows[start : start + limit]
    for r in rows:
        mark = ">" if r["id"] == st.selected else " "
        tps = f"{r['tps']:.1f}" if r["tps"] is not None else "-"
        line = Text(
            f"{mark} {fit(r['id'], idw, ascii_=st.ascii)} {fit(r['model'], mw, ascii_=st.ascii)} {fit(r['stage'], 11)} "
            f"{fit(human_tokens(r['prompt']), 6, right=True)} {fit(human_tokens(r['cached']), 6, right=True)} "
            f"{fit(human_tokens(r['gen']), 5, right=True)} {fit(tps, 6, right=True)} "
            f"{fit(human_ms(r['ttft_ms']), 6, right=True)} {fit(human_secs(r['age_s']), 6, right=True)}"
            + (f" {fit(r['path'], 10, ascii_=st.ascii)}" if wide else "")
        )
        line = Text(line.plain[:width], style="bold reverse" if mark == ">" else "")
        out.append(line)
    return out


def _errors(
    snap: top_data.Snapshot, width: int, limit: int, st: ViewState
) -> list[Text]:
    if "recent" in snap.unavailable:
        return [
            _bar_title("ERRORS (n/a)", width),
            Text(f"  finished-request feed: {snap.unavailable['recent']}", style="dim"),
        ]
    errs = top_data.errors(snap.recent)
    out = [
        _bar_title(f"ERRORS ({len(errs)} of last {len(snap.recent)} finished)", width)
    ]
    if not errs:
        out.append(Text("  none", style="dim"))
        return out
    for r in errs[-limit:][::-1]:
        when = human_secs(snap.t - float(r.get("t") or snap.t)) + " ago"
        why = r.get("status") or (
            "cancelled" if r.get("cancelled") else r.get("finish_reason")
        )
        out.append(
            Text(
                f"! {fit(r.get('request_id'), 14, ascii_=st.ascii)} {fit(r.get('model'), 16, ascii_=st.ascii)} "
                f"{fit(why, 9)} {fit(r.get('path'), 22, ascii_=st.ascii)} {when}"[
                    :width
                ],
                style="red",
            )
        )
    return out


def _detail(snap: top_data.Snapshot, st: ViewState, width: int) -> list[Text]:
    row = next(
        (r for r in top_data.request_rows(snap.status) if r["id"] == st.selected), None
    )
    if row is None:
        return [_bar_title("REQUEST (gone: it finished)", width), Text("  press esc")]
    raw = row["raw"]
    off = raw.get("offsets_ms") or {}
    out = [_bar_title(f"REQUEST {row['id']}", width)]

    def kv(k: str, v: Any) -> None:
        out.append(Text(f"  {k:<16}{_dash(v)}"))

    kv("model", row["model"])
    kv("path / stream", f"{_dash(row['path'])} / {_dash(row['stream'])}")
    kv("client", "- (the server does not publish it)")
    kv("stage", row["stage"])
    kv(
        "prompt tokens",
        f"{_dash(row['prompt'])} ({_dash(row['cached'])} from cache{', tier ' + raw['cache_tier'] if raw.get('cache_tier') else ''})",
    )
    if raw.get("processed_tokens") is not None:
        kv(
            "prefilled",
            f"{raw['processed_tokens']} tokens at {_dash(raw.get('tokens_per_second'))} tok/s, eta {human_secs(raw.get('eta_s'))}",
        )
    kv("generated", row["gen"])
    kv("decode tok/s", row["tps"])
    kv("age", human_secs(row["age_s"]))
    for name in ("admit", "prefill_start", "first_token", "last_token"):
        kv("t " + name, human_ms(off.get(name)))
    if raw.get("queue_position") is not None and row["phase"] == "queued":
        kv(
            "queue",
            f"position {raw['queue_position']}, wait >= {human_ms(raw.get('queue_est_wait_ms'))}"
            + (f", {raw['queue_reason']}" if raw.get("queue_reason") else ""),
        )
    if raw.get("cancelled"):
        kv("cancelled", True)
    out.append(Text("  esc back", style="dim"))
    return out


def _help(width: int) -> list[Text]:
    lines = [
        "q / ctrl-c   quit            p   pause (freezes the screen and the polling)",
        "s            next sort column (age, tok/s, prompt, gen, ttft, model, stage)",
        "r            reverse sort    /   filter by id, model, stage or path (enter keeps, esc clears)",
        "j k up down  select request  enter  detail of the selected request   e  errors panel",
        "?            this help       esc    close detail / help",
        "",
        "* before a model = pinned. Fields the server does not publish show '-': client, layer kind, per-request spec rounds.",
    ]
    return [_bar_title("HELP", width)] + [Text("  " + ln) for ln in lines]


# -- frame --------------------------------------------------------------------


def render(
    snap: top_data.Snapshot, st: ViewState, width: int = 80, height: int | None = 24
) -> list[Text]:
    """The frame as lines, at most ``height`` of them (``None``: as many as needed) and at most ``width`` wide."""
    lines: list[Text] = [_header(snap, st, width)]
    if st.help:
        lines += _help(width)
    elif snap.status is None:
        lines.append(
            Text(f"  waiting for the server: {snap.error or '...'}", style="yellow")
        )
    elif st.detail:  # the detail replaces the panels: it needs the rows
        lines += _engine(snap, st, width)[:1]
        lines += _detail(snap, st, width)
    else:
        lines += _engine(snap, st, width)
        lines += _memory(snap, st, width)
        lines += _power(snap, width)
        lines.append(_apc_spec(snap))
        small = height is not None and height < 26
        n_models = len(top_data.model_rows(snap))
        lines += _models(
            snap, width, st, limit=n_models if height is None else (2 if small else 4)
        )
        show_err = st.show_errors and not (height is not None and height < 22)
        err_lines = 5 if show_err else 0
        room = (
            None if height is None else max(3, height - len(lines) - 2 - err_lines - 2)
        )
        lines += _requests(snap, st, width, room)
        if show_err:
            spare_rows = (
                3 if height is None else max(3, min(8, height - 1 - len(lines) - 1))
            )
            lines += _errors(snap, width, limit=spare_rows, st=st)
    footer = Text()
    if st.typing:
        footer.append(f"filter: {st.filter}_  (enter keeps, esc clears)", style="bold")
    else:
        footer.append(KEYS_HELP[: width - 1], style="dim")
    if height is not None:
        lines = lines[: height - 1]
        lines += [Text("")] * max(0, height - 1 - len(lines))
    lines.append(footer)
    for ln in lines:
        ln.truncate(width)
    return lines


def frame_text(
    snap: top_data.Snapshot, st: ViewState, width: int = 80, height: int | None = None
) -> str:
    return "\n".join(ln.plain.rstrip() for ln in render(snap, st, width, height))
