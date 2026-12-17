"""A report made from saved result files: one self-contained HTML page (stdlib only).

It reads result files and lot directories and nothing else: no GPU, no driver, no PyTorch, no
network. Every string that comes from a result file is escaped, and every value is read
defensively, because the files may come from somebody else. The wording of findings, check
lines and the "not covered" note is the wording the terminal report prints.
"""

from __future__ import annotations

import hashlib
import html
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import version as tool_version
from .coverage import (
    _BASE, _num, check_lines, count, lot_speed, lot_speed_line, not_covered, speed_facts, together_others,
)
from .lot import ABORTED, NOT_TESTED, TESTED, lot_finished, read_lot
from .report import _ABORT_TEXT, _MEASUREMENTS, _fmt, _pcie_link

NO_GRADE = (
    "This report shows no grade: a grade compares a card with other cards of its model, "
    "and that needs the comparison server."
)
NOTHING_SENT = "It was made from saved result files. Nothing was uploaded and no GPU was read to make it."
HOW_TO_CHECK = (
    "To check that a result file you were given is the one this report was made from, compute its "
    "SHA-256 (for example with: sha256sum gpu0.json, or shasum -a 256 gpu0.json) and compare it "
    "with the value below."
)
NA = "n/a"
MAX_TEXT = 2000  # longest piece of text taken from a file that is shown


class ExportError(ValueError):
    """An input cannot be read as a result or a lot; the message is one line."""


@dataclass
class Run:
    result: dict
    source: int  # index into the inputs
    file: str  # the file's name
    sha256: str
    position: int | None = None  # in its lot
    gpu_index: Any = None


@dataclass
class Source:
    path: str  # as given; never shown: a report goes to somebody else, and a path can name people
    kind: str  # "lot" or "file"
    name: str = ""  # the last part of the path, which is what the report shows
    summary: dict | None = None
    summary_sha256: str | None = None
    runs: list[Run] = field(default_factory=list)


# ---- reading -------------------------------------------------------------------------------


def _d(v: Any) -> dict:
    return v if isinstance(v, dict) else {}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_bytes(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as e:
        raise ExportError(f"cannot read {path}: {e.strerror or e}") from None


def _read_file(path: Path, index: int) -> Source:
    data = _read_bytes(path)
    try:
        result = json.loads(data)
    except ValueError:
        raise ExportError(f"{path} is not valid JSON") from None
    if not isinstance(result, dict) or "schema_version" not in result:
        raise ExportError(f"{path} is not a gpucheck result")
    lot = _d(result.get("lot"))
    run = Run(result, index, path.name, _sha(data), position=count(lot.get("position"), hi=1024),
              gpu_index=_d(result.get("inventory")).get("gpu_index"))
    return Source(str(path), "file", runs=[run])


def _read_lot(path: Path, index: int) -> Source:
    try:
        summary, results = read_lot(path)  # refuses a card file changed after the run
    except ValueError as e:
        raise ExportError(str(e)) from None
    source = Source(str(path), "lot", summary=summary, summary_sha256=_sha(_read_bytes(path / "lot.json")))
    cards = [c for c in sorted(summary["cards"], key=lambda c: c["position"]) if c.get("file")]
    for card, result in zip(cards, results):
        data = _read_bytes(path / card["file"])
        try:
            same = json.loads(data) == result
        except ValueError:
            same = False
        if not same:  # replaced between the two reads
            raise ExportError(f"card file {path / card['file']} changed while it was being read")
        source.runs.append(Run(result, index, card["file"], _sha(data), card["position"], card.get("gpu_index")))
    return source


def read_inputs(paths: list[str]) -> list[Source]:
    """Read every path (a result file or a lot directory). A path given twice is read once."""
    sources: list[Source] = []
    seen: set[Path] = set()
    for raw in paths:
        path = Path(raw)
        try:
            key = path.resolve()
        except OSError:
            key = path
        if key in seen:
            continue
        seen.add(key)
        if not path.exists():
            raise ExportError(f"cannot read {path}: no such file or directory")
        sources.append(_read_lot(path, len(sources)) if path.is_dir() else _read_file(path, len(sources)))
    if not sources:
        raise ExportError("nothing to export")
    for source in sources:
        try:
            source.name = Path(source.path).resolve().name or "input"
        except OSError:
            source.name = Path(source.path).name or "input"
    names = [source.name for source in sources]
    for n, source in enumerate(sources, 1):
        if names.count(source.name) > 1:  # two inputs with the same last part: tell them apart
            source.name = f"{source.name} (input {n})"
    return sources


# ---- text helpers --------------------------------------------------------------------------


def _e(v: Any) -> str:
    """Any value from a file as escaped text."""
    if v is None:
        return NA
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        v = _fmt(v, "")
    if not isinstance(v, (str, int)):
        return NA
    text = "".join(ch if ch.isprintable() else " " for ch in str(v))
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT] + "..."
    return html.escape(text, quote=True)


def _text(v: Any) -> str | None:
    return v if isinstance(v, str) and v else None


def _started(run: Run) -> str:
    return _text(_d(run.result.get("timing")).get("started_utc")) or ""


def _made_by(run: Run) -> str:
    v = _text(_d(run.result.get("timing")).get("gpucheck_version"))
    return v or "not recorded (made before gpucheck 0.4.0)"


def _how_run(result: dict) -> str:
    others = together_others(result)
    if others is None:
        return "alone"
    return f"loaded together with {others} other card{'' if others == 1 else 's'}"


def _outcome(result: dict) -> str:
    aborted = result.get("aborted")
    if not aborted:
        return "ran to the end"
    why = _ABORT_TEXT.get(aborted) if isinstance(aborted, str) else None
    return f"stopped early: {why or aborted if isinstance(aborted, str) else 'reason not readable'}"


def _codes(result: dict) -> list[str]:
    out = []
    findings = result.get("findings")
    for f in findings if isinstance(findings, list) else []:
        code = _d(f).get("code")
        if isinstance(code, str):
            out.append(code)
    return out


def _source_name(source: Source) -> str:
    label = _text(_d(source.summary).get("label")) if source.summary else None
    return f"{label} ({source.name})" if label else source.name


def _signed(v: float, unit: str) -> str:
    return f"{'+' if v >= 0 else '-'}{_fmt(abs(round(v, 2)) + 0.0, unit)}"


def difference(a: dict, b: dict, i: int, j: int) -> str:
    """One sentence stating how sustained throughput and steady temperature differ between two
    runs of a card. It states the figures and judges nothing."""
    ma, mb = _d(a.get("metrics")), _d(b.get("metrics"))
    parts = []
    ta, tb = _num(ma.get("sustained_tflops")), _num(mb.get("sustained_tflops"))
    if ta is None or tb is None:
        parts.append("sustained throughput was not measured in both runs")
    else:
        pct = f" ({(tb - ta) / ta * 100:+.1f}%)" if ta > 0 else ""
        parts.append(f"sustained throughput went from {_fmt(ta, '')} to {_fmt(tb, 'TFLOPS')}{pct}")
    ca, cb = _num(ma.get("steady_temp_c")), _num(mb.get("steady_temp_c"))
    if ca is None or cb is None:
        parts.append("steady temperature was not measured in both runs")
    else:
        parts.append(f"steady temperature went from {_fmt(ca, '')} to {_fmt(cb, 'C')} ({_signed(cb - ca, 'C')})")
    return f"Between run {i} and run {j}: {'; '.join(parts)}."


# ---- grouping ------------------------------------------------------------------------------


@dataclass
class Card:
    key: Any
    uuid_hash: str | None
    runs: list[Run] = field(default_factory=list)
    entries: dict[int, dict] = field(default_factory=dict)  # by source: its lot.json entry
    model: Any = None
    serial: Any = None
    gpu_index: Any = None


def group(sources: list[Source]) -> list[Card]:
    """One Card per card identifier, in order of first appearance; runs in time order. A card
    without an identifier (it could not be read) stands on its own."""
    cards: dict[Any, Card] = {}

    def card_for(uuid_hash: Any, fallback: tuple) -> Card:
        uid = _text(uuid_hash)
        key = uid or fallback
        if key not in cards:
            cards[key] = Card(key, uid)
        return cards[key]

    for i, source in enumerate(sources):
        by_position = {run.position: run for run in source.runs}
        if source.summary is not None:
            for entry in sorted(source.summary["cards"], key=lambda c: c["position"]):
                run = by_position.get(entry["position"])
                uid = _d(run.result.get("inventory")).get("uuid_hash") if run else entry.get("uuid_hash")
                card = card_for(uid, ("input", i, entry["position"]))
                card.entries[i] = entry
                if run:
                    card.runs.append(run)
                for attr, value in (("model", entry.get("model_name")), ("serial", entry.get("serial")),
                                    ("gpu_index", entry.get("gpu_index"))):
                    if getattr(card, attr) is None and value is not None:
                        setattr(card, attr, value)
        else:
            run = source.runs[0]
            card = card_for(_d(run.result.get("inventory")).get("uuid_hash"), ("input", i, 0))
            card.runs.append(run)
    for card in cards.values():
        card.runs.sort(key=lambda r: (_started(r) == "", _started(r)))  # stable: input order breaks ties
        for run in card.runs:
            inv = _d(run.result.get("inventory"))
            for attr, value in (("model", inv.get("model_name")), ("serial", inv.get("serial")),
                                ("gpu_index", inv.get("gpu_index") if inv.get("gpu_index") is not None else run.gpu_index)):
                if getattr(card, attr) is None and value is not None:
                    setattr(card, attr, value)
    return list(cards.values())


# ---- HTML ----------------------------------------------------------------------------------

_CSS = """
body{font-family:-apple-system,"Segoe UI",Helvetica,Arial,sans-serif;font-size:14px;line-height:1.45;
color:#111;background:#fff;margin:0 auto;padding:24px;max-width:1100px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:28px 0 8px;border-bottom:2px solid #111;padding-bottom:4px}
h3{font-size:15px;margin:18px 0 6px}p{margin:6px 0}
table{border-collapse:collapse;width:100%;margin:8px 0;table-layout:fixed}
th,td{border:1px solid #bbb;padding:4px 7px;text-align:left;vertical-align:top;overflow-wrap:anywhere;word-break:break-word}
th{background:#f0f0f0;font-weight:600}
td.k,th.k{width:24%;background:#f7f7f7;font-weight:600}
.mono{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px}
.note{border:1px solid #bbb;background:#f7f7f7;padding:8px 10px;margin:10px 0}
.small{font-size:12px;color:#333}
table.files .k{width:11%}table.files th:nth-child(2){width:48%}table.files th:nth-child(3){width:10%}
table.files td{font-size:12px}table.files .mono{font-size:9.5px}
thead{display:table-header-group}
.finding{margin:4px 0 8px}.finding .code{font-weight:600}
.diff{font-weight:600;margin:8px 0}
section.card{margin-top:28px}
.run{border-left:3px solid #999;padding-left:10px;margin:14px 0}
ul{margin:4px 0 4px 18px;padding:0}
@page{margin:14mm}
@media print{
body{font-size:10pt;padding:0;max-width:none}
section.card{break-before:page;page-break-before:always}
section.provenance{break-before:page;page-break-before:always}
tr,.finding,.note,.diff,h2,h3{break-inside:avoid;page-break-inside:avoid}
h2,h3{break-after:avoid;page-break-after:avoid}
th,td.k{-webkit-print-color-adjust:exact;print-color-adjust:exact}
}
"""


def _table(header: list[str] | None, rows: list[list[str]], first_is_key: bool = True, cls: str = "") -> str:
    """Cells are already escaped."""
    out = [f'<table class="{cls}">' if cls else "<table>"]
    if header:  # in a thead, so that a table printed over two pages repeats its headings
        out.append("<thead><tr>" + "".join(
            f'<th class="k">{h}</th>' if first_is_key and n == 0 else f"<th>{h}</th>" for n, h in enumerate(header)
        ) + "</tr></thead>")
    for row in rows:
        out.append("<tr>" + "".join(
            f'<td class="k">{c}</td>' if first_is_key and n == 0 else f"<td>{c}</td>" for n, c in enumerate(row)
        ) + "</tr>")
    out.append("</table>")
    return "".join(out)


def _summary_cell(card: Card, source_index: int, source: Source) -> str:
    entry = card.entries.get(source_index)
    runs = [r for r in card.runs if r.source == source_index]
    if entry is not None:
        kind, reason = entry.get("outcome"), entry.get("reason")
        if kind == NOT_TESTED:
            return f"not tested: {_e(reason)}"
        run = runs[0] if runs else None
        codes = _codes(run.result) if run else [c for c in entry.get("findings") or [] if isinstance(c, str)]
        listed = ", ".join(_e(c) for c in codes) or "no findings"
        if kind == ABORTED:
            return f"stopped early ({_e(reason)}): {listed}"
        if kind == TESTED:
            return f"tested: {listed}"
        return _e(kind)
    if runs:
        result = runs[0].result
        listed = ", ".join(_e(c) for c in _codes(result)) or "no findings"
        if result.get("aborted"):
            return f"{_e(_outcome(result))}: {listed}"
        return f"tested: {listed}"
    return "not in this input"


def _summary(sources: list[Source], cards: list[Card]) -> str:
    out = ["<h2>Summary</h2>"]
    for source in sources:
        s = source.summary
        if s is None:
            continue
        bits = [f"Lot <strong>{_e(_source_name(source))}</strong>: {_e(s.get('size'))} position{'' if s.get('size') == 1 else 's'}"]
        if s.get("together") is True:
            bits.append("the cards were loaded at the same time (measurements only)")
        else:
            bits.append("the cards were tested one after another")
        if not lot_finished(s):
            bits.append("this lot did not finish (its run was stopped from outside), so the cards not reached "
                        "are recorded as not tested")
        out.append(f"<p>{'; '.join(bits)}.</p>")
        results = [r.result for r in source.runs]
        speeds = [x for x in (lot_speed_line(lot_speed(results)), lot_speed_line(lot_speed(results, True))) if x]
        if speeds:
            out += [f"<p>{_e(x)}.</p>" for x in speeds]
            out.append("<p>These are measurements: they are not compared with any expected value.</p>")
    header = ["GPU", "Model", "Card identifier"]
    serials = any(c.serial for c in cards)
    if serials:
        header.append("Serial number")
    header += [_e(_source_name(s)) for s in sources]
    rows = []
    for card in cards:
        row = [_e(card.gpu_index) if card.gpu_index is not None else "?", _e(card.model) if card.model is not None else "unknown",
               f'<span class="mono">{_e(card.uuid_hash)}</span>' if card.uuid_hash else "not recorded"]
        if serials:
            row.append(_e(card.serial) if card.serial else "not recorded")
        row += [_summary_cell(card, i, s) for i, s in enumerate(sources)]
        rows.append(row)
    out.append(_table(header, rows, first_is_key=False))
    out.append('<p class="small">Each column on the right is one input. "tested" lists the findings of that run by '
               "their codes; the full text of every finding is in the card's section below.</p>")
    return "".join(out)


def _inventory_rows(runs: list[Run]) -> list[list[str]]:
    def row(label: str, fn) -> list[str]:
        return [label] + [fn(_d(r.result.get("inventory")), r.result) for r in runs]

    def pcie(inv: dict, _r) -> str:
        try:
            return _e(_pcie_link(inv))
        except Exception:
            return NA

    rows = [
        row("Driver", lambda inv, _r: _e(inv.get("driver"))),
        row("Firmware (VBIOS)", lambda inv, _r: _e(inv.get("vbios_version"))),
        row("PCIe link", pcie),
        row("Power limit", lambda inv, _r: _e(_fmt(_num(inv.get("power_limit_w")), "W"))),
        row("ECC enabled", lambda inv, _r: _e(inv.get("ecc_enabled"))),
        row("Lifetime memory errors, corrected", lambda inv, _r: _e(inv.get("ecc_aggregate_corrected"))),
        row("Lifetime memory errors, uncorrected", lambda inv, _r: _e(inv.get("ecc_aggregate_uncorrected"))),
        row("Remapped rows", lambda inv, _r: _e(inv.get("remapped_rows"))),
        row("Retired pages", lambda inv, _r: _e(inv.get("retired_pages"))),
    ]
    # A value no run recorded (a card that does not report it) is left out, not listed as n/a.
    return [r for r in rows if any(cell != NA for cell in r[1:])]


def _measurement_rows(runs: list[Run]) -> list[list[str]]:
    rows = []
    for key, label, unit in _MEASUREMENTS:
        rows.append([_e(label)] + [_e(_fmt(_num(_d(r.result.get("metrics")).get(key)), unit)) for r in runs])
    seen_row = ["Throttle reasons seen"]
    for r in runs:
        met = _d(r.result.get("metrics"))
        seen = [s for s in met.get("throttle_reasons_seen") or [] if isinstance(s, str)] \
            if isinstance(met.get("throttle_reasons_seen"), list) else []
        gaps = met.get("telemetry_gaps") if isinstance(met.get("telemetry_gaps"), list) else []
        seen_row.append(_e(", ".join(seen)) if seen else ("unknown" if "throttle_reasons" in gaps else "none"))
    rows.append(seen_row)
    return rows


def _run_length(result: dict) -> str:
    cfg = _d(result.get("config"))
    base, load = _num(cfg.get("baseline_s")), _num(cfg.get("load_s"))
    if base is None or load is None:
        return NA
    return f"{_fmt(base, 's')} idle baseline, {_fmt(load, 's')} load"


def _speed_table(result: dict, under_load: bool = False) -> str:
    facts = speed_facts(result, under_load)
    if not facts or not facts["pairs"]:
        return ""
    rows = [[f"GPU {p['peer']}", _e(_fmt(p["out"], "GiB/s")), _e(_fmt(p["in"], "GiB/s"))] for p in facts["pairs"]]
    what = "NVLink transfer speed" if facts["over_nvlink"] else "Copy speed between cards (path not confirmed as NVLink)"
    if under_load:
        n = facts["cards_loaded"]
        when = f"measured again while {n} card{'' if n == 1 else 's'} ran a load"
    else:
        when = "measured after the load"
    return f"<h3>{what}, {when}</h3>" + _table(
        ["Other card", "From this card to it", "From it to this card"], rows, cls="speed")


def _run_details(n: int, run: Run, sources: list[Source]) -> str:
    result = run.result
    out = [f'<div class="run"><h3>Run {n}: {_e(_how_run(result))}, {_e(_source_name(sources[run.source]))}</h3>']
    pre = _d(result.get("preflight"))
    reasons = [r for r in pre.get("reasons") or [] if isinstance(r, str)] if isinstance(pre.get("reasons"), list) else []
    if pre.get("mode") == "measurements_only" or reasons:
        notes = "; ".join(_e(r) for r in reasons) or "measurements only"
        out.append(f'<p class="small">Preflight: {notes}</p>')
    out.append("<p><strong>Findings</strong></p>")
    findings = result.get("findings")
    shown = [f for f in findings if isinstance(f, dict)] if isinstance(findings, list) else []
    if shown:
        for f in shown:
            out.append(
                f'<div class="finding"><span class="code">[{_e(str(f.get("severity", "")).upper() if isinstance(f.get("severity"), str) else None)}] '
                f'{_e(f.get("code"))}</span> (confidence: {_e(f.get("confidence"))})<br>{_e(f.get("message"))}</div>'
            )
    else:
        out.append("<p>none found by this test</p>")
    lines = check_lines(result)
    if lines:
        out.append("<p><strong>Extra checks</strong></p><ul>")
        out += [f"<li>{_e(label)}: {_e(text)}</li>" for label, text in lines]
        out.append("</ul>")
    out.append(_speed_table(result))
    out.append(_speed_table(result, under_load=True))
    out.append(f'<p><strong>Not covered</strong></p><p>{_e(not_covered(result))}</p></div>')
    return "".join(out)


def _card_section(card: Card, sources: list[Source]) -> str:
    runs = card.runs
    gpu = f"GPU {_e(card.gpu_index)}" if card.gpu_index is not None else "GPU"
    out = [f'<section class="card"><h2>{gpu}: {_e(card.model) if card.model is not None else "unknown model"}</h2>']
    identity = [["Model", _e(card.model)], ["Card identifier", f'<span class="mono">{_e(card.uuid_hash)}</span>']]
    serials = []
    for r in runs:
        s = _text(_d(r.result.get("inventory")).get("serial"))
        if s and s not in serials:
            serials.append(s)
    if serials:
        identity.append(["Serial number", ", ".join(_e(s) for s in serials)])
    out.append(_table(None, identity))
    header = [""] + [f"Run {n}" for n in range(1, len(runs) + 1)]
    rows = [
        ["How it was run"] + [_e(_how_run(r.result)) for r in runs],
        ["Input"] + [_e(_source_name(sources[r.source])) for r in runs],
        ["File"] + [_e(r.file) for r in runs],
        ["Started (UTC)"] + [_e(_d(r.result.get("timing")).get("started_utc")) for r in runs],
        ["Ended (UTC)"] + [_e(_d(r.result.get("timing")).get("ended_utc")) for r in runs],
        ["Run length"] + [_e(_run_length(r.result)) for r in runs],
        ["How it ended"] + [_e(_outcome(r.result)) for r in runs],
        ["Findings"] + [", ".join(_e(c) for c in _codes(r.result)) or "none" for r in runs],
    ]
    rows += _measurement_rows(runs) + _inventory_rows(runs)
    out.append(_table(header, rows))
    for n in range(1, len(runs)):
        out.append(f'<p class="diff">{_e(difference(runs[n - 1].result, runs[n].result, n, n + 1))}</p>')
    for n, run in enumerate(runs, 1):
        out.append(_run_details(n, run, sources))
    out.append("</section>")
    return "".join(out)


def _provenance(sources: list[Source]) -> str:
    out = ['<section class="provenance"><h2>Where this report comes from</h2>', f"<p>{HOW_TO_CHECK}</p>"]
    for source in sources:
        s = source.summary
        if s is not None:
            out.append(f"<h3>Lot directory {_e(source.name)}</h3>")
            out.append(_table(None, [
                ["Label", _e(s.get("label")) if s.get("label") else "none"],
                ["Lot ID", f'<span class="mono">{_e(s.get("lot_id"))}</span>'],
                ["Created (UTC)", _e(s.get("created_utc"))],
                ["Finished", "yes" if lot_finished(s) else "no: the run was stopped from outside before it ended"],
                ["Card files checked", "each card file matches the run ID recorded for it in lot.json"],
            ]))
        else:
            out.append(f"<h3>Result file {_e(source.name)}</h3>")
        rows = []
        if source.summary_sha256:
            rows.append(["lot.json", f'<span class="mono">{source.summary_sha256}</span>', "", ""])
        for run in source.runs:
            timing = _d(run.result.get("timing"))
            rows.append([_e(run.file), f'<span class="mono">{run.sha256}</span>', _e(_made_by(run)),
                         f'{_e(timing.get("started_utc"))} to {_e(timing.get("ended_utc"))}'])
        out.append(_table(["File", "SHA-256", "Made by gpucheck", "Run started to ended (UTC)"], rows, cls="files"))
    out.append("</section>")
    return "".join(out)


def render_export(sources: list[Source], now: datetime | None = None) -> str:
    """The whole report as one HTML document."""
    cards = group(sources)
    when = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    tested = [c for c in cards if c.runs]
    runs = sum(len(c.runs) for c in cards)
    head = (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>gpucheck test report</title><style>{_CSS}</style></head><body>"
    )
    intro = [
        "<h1>gpucheck test report</h1>",
        f'<p class="small">Made {when} by gpucheck {_e(tool_version())}, an open-source GPU test. '
        f"{len(cards)} card{'' if len(cards) == 1 else 's'}, {runs} run{'' if runs == 1 else 's'}, "
        f"{len(sources)} input{'' if len(sources) == 1 else 's'}.</p>",
        f'<div class="note"><p>{_e(_BASE)} Each run below says what it did and did not cover.</p>'
        f"<p>{_e(NO_GRADE)}</p><p>{NOTHING_SENT}</p></div>",
    ]
    body = [_summary(sources, cards)]
    body += [_card_section(card, sources) for card in tested]
    body.append(_provenance(sources))
    return head + "".join(intro) + "".join(body) + "</body></html>\n"


def write_report(paths: list[str], out: str) -> None:
    """Read the inputs and write the report. Raises ExportError with a one-line message."""
    text = render_export(read_inputs(paths))
    try:
        Path(out).write_text(text, encoding="utf-8")
    except OSError as e:
        raise ExportError(f"cannot write {out}: {e.strerror or e}") from None
