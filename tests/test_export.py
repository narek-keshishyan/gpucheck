"""--export: a self-contained HTML report made from saved results, with nothing uploaded."""

import hashlib
import json
import re
import socket
import sys

import pytest

from gpucheck import cli
from gpucheck.cli import main
from gpucheck.coverage import NOT_COVERED
from gpucheck.export import NO_GRADE


def make_lot(tmp_path, name, fake, *flags):
    d = tmp_path / name
    main(["--fake", fake, "--offline", "--quick", "--lot-dir", str(d), *flags])
    return d


def make_single(tmp_path, name="r.json", fake="healthy", *flags):
    p = tmp_path / name
    main(["--fake", fake, "--offline", "--quick", "--json", str(p), *flags])
    return p


def export(tmp_path, *paths, name="report.html"):
    out = tmp_path / name
    rc = main(["--export", *(str(p) for p in paths), "--out", str(out)])
    return rc, out.read_text() if out.exists() else None


def text_of(html):
    """The report as a reader sees it: tags removed, entities decoded, whitespace collapsed."""
    import html as h

    return " ".join(h.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"<style.*?</style>", " ", html, flags=re.S))).split())


def sections(html):
    """How many cards have a section of their own."""
    return html.count('<section class="card">')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---- one result ----------------------------------------------------------------------------


def test_a_single_result_becomes_a_report(tmp_path, capsys):
    p = make_single(tmp_path)
    result = json.loads(p.read_text())
    capsys.readouterr()
    rc, html = export(tmp_path, p)
    assert rc == 0 and html.lstrip().lower().startswith("<!doctype html>")
    t = text_of(html)
    assert "NVIDIA H100 80GB HBM3" in t
    assert result["inventory"]["uuid_hash"] in t
    assert "Sustained throughput" in t and "950 TFLOPS" in t
    assert "Steady-state temperature" in t
    assert "alone" in t
    assert NOT_COVERED in t
    assert "none found by this test" in t
    assert "Report written to" in capsys.readouterr().out


def test_the_report_shows_no_grade_and_says_why(tmp_path):
    rc, html = export(tmp_path, make_single(tmp_path))
    t = text_of(html)
    assert NO_GRADE in t
    assert "compares a card with other cards of its model" in NO_GRADE
    assert not re.search(r"\bGrade [A-F]\b", t) and "PASS" not in t.upper().replace("PASSWORD", "")


def test_provenance_names_every_source_file_with_its_sha256_and_the_version_that_made_it(tmp_path):
    from importlib.metadata import version

    d = make_lot(tmp_path, "lot", "healthy,healthy", "--label", "Rack 4")
    rc, html = export(tmp_path, d)
    t = text_of(html)
    for name in ("lot.json", "gpu0.json", "gpu1.json"):
        assert name in t and sha(d / name) in t
    assert version("gpucheck-cli") in t
    r0 = json.loads((d / "gpu0.json").read_text())
    assert r0["timing"]["gpucheck_version"] == version("gpucheck-cli")
    assert r0["timing"]["started_utc"] in t and r0["timing"]["ended_utc"] in t
    assert "Rack 4" in t and json.loads((d / "lot.json").read_text())["lot_id"] in t


def test_a_result_from_before_the_version_was_recorded_says_so(tmp_path):
    p = make_single(tmp_path)
    data = json.loads(p.read_text())
    del data["timing"]["gpucheck_version"]
    p.write_text(json.dumps(data))
    assert "not recorded" in text_of(export(tmp_path, p)[1])


def test_the_report_is_self_contained(tmp_path):
    d = make_lot(tmp_path, "lot", "nvlink,nvlink", "--thorough", "--together")
    rc, html = export(tmp_path, d)
    low = html.lower()
    for needle in ("<script", "<link", "<img", "<iframe", "src=", "href=", "url(", "@import", "http://", "https://"):
        assert needle not in low, needle
    assert "<style>" in low and "@media print" in low and "break-" in low


# ---- lots ----------------------------------------------------------------------------------


def test_a_lot_lists_every_position_and_reports_each_card(tmp_path):
    d = make_lot(tmp_path, "lot", "tim_degraded,healthy,healthy", "--label", "Rack 4")
    rc, html = export(tmp_path, d)
    assert rc == 0
    t = text_of(html)
    summary = json.loads((d / "lot.json").read_text())
    for c in summary["cards"]:
        assert c["uuid_hash"] in t
    assert sections(html) == 3
    assert "HOT_UNDER_LOAD" in t
    hot = next(f for f in json.loads((d / "gpu0.json").read_text())["findings"] if f["code"] == "HOT_UNDER_LOAD")
    assert hot["message"] in t  # the same words the terminal report prints


def test_cards_that_were_not_tested_are_listed_with_the_reason(tmp_path):
    d = make_lot(tmp_path, "lot", "healthy,busy,healthy")
    rc, html = export(tmp_path, d)
    t = text_of(html)
    reason = json.loads((d / "lot.json").read_text())["cards"][1]["reason"]
    assert reason and "not tested" in t and reason in t
    assert rc == 0


def test_an_interrupted_lot_shows_the_cards_kept_and_the_ones_interrupted(tmp_path, monkeypatch):
    real, calls = cli.execute_run, []

    def flaky(*a, **kw):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return real(*a, **kw)

    monkeypatch.setattr(cli, "execute_run", flaky)
    d = make_lot(tmp_path, "lot", "healthy,healthy,healthy")
    monkeypatch.setattr(cli, "execute_run", real)
    rc, html = export(tmp_path, d)
    t = text_of(html)
    assert rc == 0 and t.count("not tested: interrupted") == 2
    # a card the run never got to was not read at all: the report must not say it could not be read
    assert "could not be read" not in t and t.count("not recorded") >= 1


def test_a_lot_whose_run_was_killed_is_reported_as_not_finished(tmp_path):
    d = make_lot(tmp_path, "lot", "healthy,healthy")
    s = json.loads((d / "lot.json").read_text())
    s["finished"] = False
    s["cards"][1].update(outcome="not_tested", reason="not reached: the run stopped before this card", file=None, run_id=None)
    (d / "lot.json").write_text(json.dumps(s))
    rc, html = export(tmp_path, d)
    t = text_of(html)
    assert rc == 0 and "did not finish" in t and "not reached: the run stopped before this card" in t


def test_a_lot_whose_card_file_was_changed_is_refused_and_nothing_is_written(tmp_path, capsys):
    d = make_lot(tmp_path, "lot", "healthy,healthy")
    p = d / "gpu0.json"
    data = json.loads(p.read_text())
    data["metrics"]["sustained_tflops"] = 2000.0
    p.write_text(json.dumps(data))
    capsys.readouterr()
    rc, html = export(tmp_path, d)
    assert rc == 1 and html is None
    assert "was changed after the run" in capsys.readouterr().err


def test_a_lot_with_no_tested_card_still_makes_a_report_of_what_happened(tmp_path):
    d = make_lot(tmp_path, "lot", "busy,busy")
    rc, html = export(tmp_path, d)
    assert rc == 0 and text_of(html).count("not tested") >= 2


# ---- the same card in several inputs -------------------------------------------------------


def test_alone_and_together_runs_of_a_card_are_shown_side_by_side(tmp_path):
    each = make_lot(tmp_path, "each", "nvlink,nvlink", "--thorough")
    both = make_lot(tmp_path, "all", "nvlink,nvlink", "--together", "--links")
    rc, html = export(tmp_path, each, both)
    t = text_of(html)
    assert rc == 0
    assert sections(html) == 2  # two cards, not four
    assert "loaded together with 1 other card" in t and "alone" in t
    assert t.count("Between run 1 and run 2") == 2
    assert "sustained throughput" in t and "steady temperature" in t
    # the runs of one card sit in one table, in time order
    first = html.index("Run 1")
    assert first < html.index("Run 2")


def test_the_difference_between_two_runs_is_stated_without_judging_it(tmp_path):
    a = make_single(tmp_path, "seller.json")
    b = make_single(tmp_path, "buyer.json")
    data = json.loads(b.read_text())
    data["metrics"]["sustained_tflops"] = 902.5
    data["metrics"]["steady_temp_c"] = 71.0
    data["timing"]["started_utc"] = "2099-01-01T00:00:00Z"
    b.write_text(json.dumps(data))
    t = text_of(export(tmp_path, b, a)[1])  # given out of order: shown in time order
    assert "Between run 1 and run 2: sustained throughput went from 950 to 902.5 TFLOPS (-5.0%)" in t
    assert "steady temperature went from 61.98 to 71 C (+9.02 C)" in t
    for word in ("worse", "better", "degraded", "healthy", "acceptable", "fail"):
        assert word not in t.split("Between run 1 and run 2")[1].split(".")[0].lower()


def test_a_sellers_lot_and_a_buyers_rerun_of_one_card_are_merged(tmp_path):
    lot = make_lot(tmp_path, "seller", "healthy,healthy", "--label", "Seller lot")
    buyer = make_single(tmp_path, "buyer.json")
    rc, html = export(tmp_path, lot, buyer)
    t = text_of(html)
    assert rc == 0 and sections(html) == 2
    assert t.count("Between run 1 and run 2") == 1
    assert "buyer.json" in t and sha(buyer) in t


def test_a_run_missing_a_measurement_states_no_difference_for_it(tmp_path):
    a, b = make_single(tmp_path, "a.json"), make_single(tmp_path, "b.json")
    data = json.loads(b.read_text())
    data["metrics"]["sustained_tflops"] = None
    b.write_text(json.dumps(data))
    t = text_of(export(tmp_path, a, b)[1])
    assert "sustained throughput was not measured in both runs" in t


# ---- checks and findings -------------------------------------------------------------------


def test_every_extra_check_is_reported_with_what_it_counted(tmp_path):
    d = make_lot(tmp_path, "lot", "nvlink,nvlink,nvlink", "--thorough", "--together")
    t = text_of(export(tmp_path, d)[1])
    assert "Driver error log: listened for error events from the driver for the whole run; none was reported" in t
    assert "Memory test: wrote 6 patterns to 72 GiB" in t
    assert "Answer check: compared 400 computed products with known results: none was wrong" in t
    assert "Loaded together: this card was loaded at the same time as 2 other cards in the same machine" in t
    assert "NVLink: 4 links, 4 active; error counters did not rise" in t
    assert "It read this card's NVLink links and copied test data between it and 2 other cards" in t


def test_failed_checks_show_their_findings(tmp_path):
    d = make_lot(tmp_path, "lot", "bad_memory,wrong_answers,xid", "--thorough")
    t = text_of(export(tmp_path, d)[1])
    for code in ("MEMTEST_MISMATCH", "WRONG_ANSWERS", "DRIVER_ERRORS"):
        assert code in t
    assert "3 words differed" in t and "Xid 79 x1" in t


def test_a_serial_number_is_shown_only_when_the_run_recorded_one(tmp_path):
    p = make_single(tmp_path)
    assert "Serial number" not in text_of(export(tmp_path, p)[1])
    data = json.loads(p.read_text())
    data["inventory"]["serial"] = "1320921000123"
    p.write_text(json.dumps(data))
    t = text_of(export(tmp_path, p)[1])
    assert "Serial number" in t and "1320921000123" in t


# ---- hostile and broken input --------------------------------------------------------------


def test_text_from_a_result_file_cannot_inject_html(tmp_path):
    evil = '<script>alert(1)</script><img src=x onerror=alert(2)>"\'&'
    d = make_lot(tmp_path, "lot", "healthy,busy", "--label", "<b>Rack</b> & <script>x</script>")
    p = make_single(tmp_path)
    data = json.loads(p.read_text())
    data["inventory"].update(model_name=evil, serial=evil, vbios_version=evil, driver=evil, uuid_hash=evil)
    data["findings"] = [{"code": evil, "severity": evil, "confidence": evil, "message": evil}]
    data["preflight"]["reasons"] = [evil]
    data["timing"].update(started_utc=evil, ended_utc=evil, gpucheck_version=evil)
    data["aborted"] = evil
    data["metrics"]["throttle_reasons_seen"] = [evil]
    data["checks"] = {"nvlink": {"status": "ran", "links": 2, "active": 2, "errors": {},
                                 "transfer": {"peers": 1, "bytes": 8, "mismatched_words": 0, "nvlink_kib": 9,
                                              "speed": {"pairs": [{"peer": evil, "out_gib_s": evil, "in_gib_s": 1.0}]}}}}
    evil_name = tmp_path / "<i>x<script>.json"
    evil_name.write_text(json.dumps(data))
    rc, html = export(tmp_path, d, evil_name)
    assert rc == 0
    assert "<script" not in html.lower() and "<img" not in html.lower() and "<b>" not in html and "<i>" not in html
    assert "onerror=alert(2)&gt;" in html  # shown as text
    assert "&lt;b&gt;Rack&lt;/b&gt; &amp; " in html


def test_values_of_the_wrong_type_do_not_break_the_report(tmp_path):
    p = make_single(tmp_path)
    data = json.loads(p.read_text())
    data["inventory"] = {"model_name": 7, "uuid_hash": None}
    data["metrics"] = "nonsense"
    data["findings"] = ["x", {"code": 1}]
    data["timing"] = []
    data["preflight"] = None
    data["checks"] = {"memtest": "x", "nvlink": {"status": "ran", "transfer": {"speed": "fast"}}}
    p.write_text(json.dumps(data))
    rc, html = export(tmp_path, p)
    assert rc == 0 and "n/a" in html


@pytest.mark.parametrize("content", ["not json", "[1, 2]", '{"no": "schema"}'])
def test_a_file_that_is_not_a_result_is_refused(tmp_path, capsys, content):
    p = tmp_path / "x.json"
    p.write_text(content)
    rc, html = export(tmp_path, p)
    assert rc == 1 and html is None
    assert len(capsys.readouterr().err.strip().splitlines()) == 1


def test_a_missing_path_is_refused(tmp_path, capsys):
    rc, html = export(tmp_path, tmp_path / "nope")
    assert rc == 1 and html is None and "nope" in capsys.readouterr().err


def test_a_report_that_cannot_be_written_is_a_one_line_error(tmp_path, capsys):
    p = make_single(tmp_path)
    capsys.readouterr()
    assert main(["--export", str(p), "--out", str(tmp_path / "missing-dir" / "r.html")]) == 1
    assert len(capsys.readouterr().err.strip().splitlines()) == 1


def test_the_same_file_given_twice_is_reported_once(tmp_path):
    p = make_single(tmp_path)
    t = text_of(export(tmp_path, p, p)[1])
    assert "Between run 1 and run 2" not in t and t.count("Run 1") >= 1 and "Run 2" not in t


# ---- what the export never does ------------------------------------------------------------


def test_export_makes_no_network_call_and_reads_no_gpu(tmp_path, monkeypatch):
    d = make_lot(tmp_path, "lot", "nvlink,nvlink", "--thorough", "--together")
    p = make_single(tmp_path)

    def refuse(*a, **kw):
        raise AssertionError("the export must not do this")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    for name in ("gpu_count", "NvmlAdapter", "TorchGemmLoad", "upload", "upload_lot", "fetch_challenge", "make_fakes"):
        monkeypatch.setattr(cli, name, refuse)
    monkeypatch.setitem(sys.modules, "pynvml", None)  # importing either would now fail
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setenv("GPUCHECK_API_KEY", "k" * 20)
    rc, html = export(tmp_path, d, p)
    assert rc == 0 and "k" * 20 not in html


def test_export_does_not_change_its_inputs(tmp_path):
    d = make_lot(tmp_path, "lot", "healthy,healthy")
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in d.iterdir()}
    export(tmp_path, d)
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in d.iterdir()}


@pytest.mark.parametrize(
    "flag",
    [["--offline"], ["--dry-run"], ["--certify"], ["--fake", "healthy"], ["--gpus", "all"], ["--quick"], ["--long"],
     ["--burn-in", "2"], ["--label", "x"], ["--lot-dir", "d"], ["--include-serial"], ["--thorough"],
     ["--driver-errors"], ["--memtest"], ["--answer-check"], ["--links"], ["--together"], ["--yes-upload"],
     ["--upload-saved", "x"], ["--server", "http://localhost:1"], ["--api-key", "k"], ["--json", "x.json"]],
)
def test_export_cannot_be_combined_with_flags_that_test_or_upload(tmp_path, flag):
    with pytest.raises(SystemExit):
        main(["--export", str(tmp_path), "--out", str(tmp_path / "r.html"), *flag])


def test_out_needs_export(tmp_path):
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path / "r.html"), "--fake", "healthy", "--offline", "--quick"])


def test_the_default_report_name(tmp_path, monkeypatch):
    p = make_single(tmp_path)
    monkeypatch.chdir(tmp_path)
    assert main(["--export", str(p)]) == 0
    assert (tmp_path / "gpucheck-report.html").exists()


def test_the_report_names_its_inputs_without_the_folders_they_were_read_from(tmp_path):
    """A report is handed to somebody else: the path on the seller's machine (which can hold a
    user name or a customer's name) is not part of it. Found on the first real 8-GPU report."""
    home = tmp_path / "home" / "a-user-name" / "customer-acme"
    home.mkdir(parents=True)
    d = make_lot(home, "server-each", "healthy,healthy")
    p = make_single(home, "buyer.json")
    rc, html = export(tmp_path, d, p)
    assert rc == 0
    assert "a-user-name" not in html and "customer-acme" not in html and str(tmp_path) not in html
    t = text_of(html)
    assert "Lot directory server-each" in t and "Result file buyer.json" in t


def test_two_inputs_with_the_same_name_are_told_apart(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one = make_lot(tmp_path / "a", "lot", "healthy,healthy")
    two = make_lot(tmp_path / "b", "lot", "healthy,healthy", "--together")
    t = text_of(export(tmp_path, one, two)[1])
    assert "Lot directory lot (input 1)" in t and "Lot directory lot (input 2)" in t


def test_table_headings_are_in_a_thead_so_a_printed_table_repeats_them_on_the_next_page(tmp_path):
    html = export(tmp_path, make_single(tmp_path))[1]
    assert html.count("<thead>") == html.count("</thead>") >= 2
    assert "<thead><tr><th" in html


def test_a_row_no_run_has_a_value_for_is_left_out_of_the_card_table(tmp_path):
    p = make_single(tmp_path)
    t = text_of(export(tmp_path, p)[1])
    assert "Firmware (VBIOS)" not in t and "PCIe link" not in t  # the simulated card reports neither
    data = json.loads(p.read_text())
    data["inventory"]["vbios_version"] = "92.00.9E.00.01"
    p.write_text(json.dumps(data))
    assert "Firmware (VBIOS) 92.00.9E.00.01" in text_of(export(tmp_path, p)[1])
