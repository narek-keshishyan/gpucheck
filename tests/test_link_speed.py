"""NVLink transfer speed: a measurement added to the card-to-card copy of an all-at-once lot.
It is a figure, never a finding, and it is called NVLink speed only when the cards' NVLink
data counters rose by about the amount that was sent."""

import json
import statistics
import sys

import pytest

import minitorch
from gpucheck import cli, coverage
from gpucheck.cli import main
from gpucheck.coverage import check_lines, not_covered, speed_facts

GIB = 1 << 30


def result_with(speed, nvlink_kib=None, **transfer):
    t = {"peers": 2, "peers_with_mismatch": 0, "bytes": 2 * (256 << 20), "mismatched_words": 0, **transfer}
    if nvlink_kib is not None:
        t["nvlink_kib"] = nvlink_kib
    if speed is not None:
        t["speed"] = speed
    return {"checks": {"nvlink": {"status": "ran", "links": 4, "active": 4, "dropped": 0, "errors": {}, "transfer": t}}}


SPEED = {"payload_bytes": 4 * GIB, "sent_bytes": 9 * GIB,
         "pairs": [{"peer": 1, "out_gib_s": 20.0, "in_gib_s": 22.0}, {"peer": 2, "out_gib_s": 18.5, "in_gib_s": 21.0}]}


# ---- reading the figures from a result -----------------------------------------------------


def test_a_result_without_speed_has_no_speed_facts():
    assert speed_facts(result_with(None, nvlink_kib=999999)) is None
    assert speed_facts({}) is None and speed_facts({"checks": "x"}) is None


def test_speed_facts_give_each_pair_and_the_range():
    f = speed_facts(result_with(SPEED, nvlink_kib=9 * GIB // 1024))
    assert f["pairs"] == [{"peer": 1, "out": 20.0, "in": 22.0}, {"peer": 2, "out": 18.5, "in": 21.0}]
    assert (f["min"], f["median"], f["max"]) == (18.5, 20.5, 22.0)
    assert f["payload"] == 4 * GIB and f["over_nvlink"] is True


@pytest.mark.parametrize("kib, over", [(9 * GIB // 1024, True), (int(0.95 * 9 * GIB) // 1024, True),
                                       (int(0.5 * 9 * GIB) // 1024, False), (0, False), (None, False)])
def test_it_is_nvlink_speed_only_when_the_data_counters_rose_by_about_the_amount_sent(kib, over):
    assert speed_facts(result_with(SPEED, nvlink_kib=kib))["over_nvlink"] is over


def test_without_the_amount_sent_it_is_not_called_nvlink_speed():
    speed = {k: v for k, v in SPEED.items() if k != "sent_bytes"}
    assert speed_facts(result_with(speed, nvlink_kib=10**9))["over_nvlink"] is False


@pytest.mark.parametrize("bad", [
    "fast", [], {"pairs": "x"}, {"pairs": []}, {"pairs": [{"peer": 1}]},
    {"pairs": [{"peer": "<b>", "out_gib_s": 1.0, "in_gib_s": 1.0}]},
    {"pairs": [{"peer": 1, "out_gib_s": float("inf"), "in_gib_s": -3}]},
    {"pairs": [{"peer": 1, "out_gib_s": True, "in_gib_s": 1e9}]},
])
def test_unreadable_speed_values_count_as_absent(bad):
    assert speed_facts(result_with(bad, nvlink_kib=10**9)) is None


def test_a_pair_with_one_readable_direction_is_kept():
    f = speed_facts(result_with({"pairs": [{"peer": 3, "out_gib_s": 12.0, "in_gib_s": "x"}]}))
    assert f["pairs"] == [{"peer": 3, "out": 12.0, "in": None}] and f["min"] == f["max"] == 12.0


# ---- the sentences -------------------------------------------------------------------------


def nvlink_line(result):
    return dict(check_lines(result))["NVLink"]


def test_the_report_line_gives_nvlink_speed_when_the_counters_showed_it():
    line = nvlink_line(result_with(SPEED, nvlink_kib=9 * GIB // 1024))
    assert ("NVLink transfer speed, measured after the load with 4 GiB each way per card pair: "
            "18.5 to 22 GiB/s (median 20.5) with 2 other cards") in line
    assert "the NVLink data counters rose during the copies" in line


def test_the_report_line_does_not_call_it_nvlink_speed_when_the_counters_did_not_show_it():
    line = nvlink_line(result_with(SPEED, nvlink_kib=1000))
    assert "NVLink transfer speed" not in line
    assert ("copy speed between cards, measured after the load with 4 GiB each way per card pair: "
            "18.5 to 22 GiB/s (median 20.5) with 2 other cards; the NVLink data counters did not rise by the "
            "amount sent, so this is not reported as NVLink speed") in line


def test_a_result_without_speed_reads_exactly_as_before():
    old = result_with(None, nvlink_kib=2 * (256 << 10))
    assert nvlink_line(old) == (
        "4 links, 4 active; error counters could not be read; copied 512 MiB of test data to and from 2 other "
        "cards: it came back unchanged; the NVLink data counters rose during the copies")


def test_the_not_covered_note_says_speed_was_measured_after_the_load_and_never_judged():
    note = not_covered(result_with(SPEED, nvlink_kib=9 * GIB // 1024))
    assert "copied test data between it and 2 other cards" in note
    assert "The transfer speed was measured after the load, not during it, and is not compared with any expected value." in note
    assert "transfer speed" not in not_covered(result_with(None, nvlink_kib=2 * (256 << 10)))
    assert "transfer speed" not in not_covered(result_with(SPEED, nvlink_kib=0))


# ---- the measurement itself, on the PyTorch stand-in ---------------------------------------


@pytest.fixture
def torch(monkeypatch):
    minitorch.reset()
    monkeypatch.setitem(sys.modules, "torch", minitorch)
    return minitorch


class Clock:
    """Advances by `step` seconds at every reading."""

    def __init__(self, step):
        self.t, self.step, self.readings = 0.0, step, 0

    def __call__(self):
        self.t += self.step
        self.readings += 1
        return self.t


def test_speed_times_each_direction_with_the_cards_synchronised_before_and_after(torch):
    from gpucheck.deepchecks import TorchTransfer

    clock = Clock(0.5)
    out = TorchTransfer(speed_chunk_bytes=GIB // 1024, speed_repeats=4, clock=clock).speed(1, 3)
    moved = 4 * (GIB // 1024)
    assert out["bytes"] == moved
    assert out["out_gib_s"] == pytest.approx(moved / GIB / 0.5) and out["in_gib_s"] == pytest.approx(moved / GIB / 0.5)
    assert clock.readings == 4  # two per direction: nothing else is inside the timed part
    a, b = "cuda:1", "cuda:3"
    sync = [("sync", a), ("sync", b)]
    assert torch.copies == [
        (a, b), *sync,                      # a first copy that is not timed
        *sync, *[(a, b)] * 4, *sync,        # there
        *sync, *[(b, a)] * 4, *sync,        # and back
    ]
    # the first, untimed copy is counted as sent, so the counters can be compared with it
    assert (out["sent_src"], out["sent_dst"]) == (moved + GIB // 1024, moved)
    assert torch.cuda.emptied == 1


def test_speed_releases_its_memory_when_a_copy_fails(torch, monkeypatch):
    from gpucheck.deepchecks import TorchTransfer

    def boom(self, other):
        raise RuntimeError("CUDA error: uncorrectable NVLink error")

    monkeypatch.setattr(minitorch.Tensor, "copy_", boom)
    with pytest.raises(RuntimeError):
        TorchTransfer(speed_chunk_bytes=800).speed(0, 1)
    assert torch.cuda.emptied == 1


def test_a_clock_that_does_not_advance_gives_no_speed_rather_than_a_division_error(torch):
    from gpucheck.deepchecks import TorchTransfer

    out = TorchTransfer(speed_chunk_bytes=800, clock=lambda: 1.0).speed(0, 1)
    assert out["out_gib_s"] is None and out["in_gib_s"] is None


def test_the_default_payload_moves_at_least_two_gib_each_way():
    from gpucheck import deepchecks

    assert deepchecks.SPEED_CHUNK_BYTES * deepchecks.SPEED_REPEATS >= 2 * GIB


# ---- from the command line -----------------------------------------------------------------


def together(tmp_path, fake, *flags, name="lot"):
    d = tmp_path / name
    rc = main(["--fake", fake, "--offline", "--quick", "--together", "--links", "--lot-dir", str(d), *flags])
    summary = json.loads((d / "lot.json").read_text())
    return rc, summary, {c["position"]: json.loads((d / c["file"]).read_text()) for c in summary["cards"] if c["file"]}


def test_every_pair_and_direction_gets_a_speed(tmp_path, capsys):
    from gpucheck.fakes import FAKE_LINK_GIB_S, SPEED_BYTES, SPEED_WARMUP_BYTES, TRANSFER_BYTES

    rc, summary, cards = together(tmp_path, "nvlink,nvlink,nvlink")
    assert rc == 0 and [c["findings"] for c in summary["cards"]] == [[], [], []]
    for pos, r in cards.items():
        t = r["checks"]["nvlink"]["transfer"]
        speed = t["speed"]
        assert [p["peer"] for p in speed["pairs"]] == [i for i in range(3) if i != pos]
        assert all(p["out_gib_s"] == FAKE_LINK_GIB_S and p["in_gib_s"] == FAKE_LINK_GIB_S for p in speed["pairs"])
        assert speed["payload_bytes"] == SPEED_BYTES
        # everything the card sent: the compared copy and the timed copies to both peers, and the
        # untimed first copy of each pair it started
        starts = 2 - pos
        assert speed["sent_bytes"] == 2 * (TRANSFER_BYTES + SPEED_BYTES) + starts * SPEED_WARMUP_BYTES
        assert t["nvlink_kib"] == speed["sent_bytes"] // 1024
        assert t["bytes"] == 2 * TRANSFER_BYTES and t["mismatched_words"] == 0  # the compared copy, as before
    out = capsys.readouterr().out
    assert "NVLink transfer speed, measured after the load with 4 GiB each way per card pair: 20 GiB/s with 2 other cards" in out
    assert "NVLink transfer speed across 3 card pairs (6 directions), measured after the load: 20 GiB/s" in out
    assert summary["link_speed"] == {"pairs": 3, "directions": 6, "min_gib_s": 20.0, "median_gib_s": 20.0,
                                     "max_gib_s": 20.0, "over_nvlink": True}


def test_a_slow_link_is_a_figure_and_never_a_finding(tmp_path, capsys):
    rc, summary, cards = together(tmp_path, "nvlink,nvlink_slow,nvlink")
    assert rc == 0 and [c["findings"] for c in summary["cards"]] == [[], [], []]
    assert summary["link_speed"]["min_gib_s"] == 0.5 and summary["link_speed"]["max_gib_s"] == 20.0
    assert summary["link_speed"]["median_gib_s"] == statistics.median([0.5, 0.5, 0.5, 0.5, 20.0, 20.0])
    assert {p["peer"]: p["out_gib_s"] for p in cards[0]["checks"]["nvlink"]["transfer"]["speed"]["pairs"]} == {1: 0.5, 2: 20.0}
    out = capsys.readouterr().out
    assert "across 3 card pairs (6 directions), measured after the load: 0.5 to 20 GiB/s (median 0.5)" in out


def test_copies_that_do_not_show_on_the_counters_are_not_called_nvlink_speed(tmp_path, capsys):
    rc, summary, cards = together(tmp_path, "nvlink_no_counter,nvlink_no_counter")
    assert cards[0]["checks"]["nvlink"]["transfer"]["speed"]["pairs"][0]["out_gib_s"] == 20.0
    assert summary["link_speed"]["over_nvlink"] is False
    out = capsys.readouterr().out
    assert "NVLink transfer speed" not in out
    assert "Copy speed between cards across 1 card pair (2 directions), measured after the load: 20 GiB/s" in out
    assert "not reported as NVLink speed" in out
    assert "data transfer over links between GPUs, or physical damage." in out


def test_a_speed_measurement_that_fails_is_warned_about_and_the_compared_copy_is_kept(tmp_path, monkeypatch, capsys):
    def boom(a, b, repeats):
        raise RuntimeError("CUDA error: out of memory")

    monkeypatch.setattr(cli, "fake_transfer_speed", boom)
    rc, summary, cards = together(tmp_path, "nvlink,nvlink")
    t = cards[0]["checks"]["nvlink"]["transfer"]
    assert rc == 0 and "speed" not in t and t["peers"] == 1 and t["mismatched_words"] == 0
    assert "link_speed" not in summary
    c = capsys.readouterr()
    assert "warning: the speed measurement between GPU 0 and GPU 1 failed (RuntimeError: CUDA error" in c.err
    assert "transfer speed" not in c.out


def test_a_sequential_lot_and_a_run_without_links_measure_no_speed(tmp_path):
    d = tmp_path / "seq"
    main(["--fake", "nvlink,nvlink", "--offline", "--quick", "--links", "--lot-dir", str(d)])
    assert "transfer" not in json.loads((d / "gpu0.json").read_text())["checks"]["nvlink"]
    assert "link_speed" not in json.loads((d / "lot.json").read_text())


def test_a_mismatch_is_still_a_finding_and_speed_is_still_measured(tmp_path):
    rc, summary, cards = together(tmp_path, "nvlink,nvlink_errors")
    assert all("LINK_TRANSFER_MISMATCH" in c["findings"] for c in summary["cards"])
    assert cards[0]["checks"]["nvlink"]["transfer"]["speed"]["pairs"][0]["peer"] == 1


def test_when_the_step_would_run_long_the_payload_is_reduced_and_no_pair_is_skipped(tmp_path, monkeypatch, capsys):
    from gpucheck import fakes

    monkeypatch.setattr(cli, "SPEED_STEP_BUDGET_S", 6.0)  # three pairs: two seconds each
    ticks = iter(range(0, 10_000, 5))  # every pair takes five seconds
    monkeypatch.setattr(cli, "_speed_clock", lambda: float(next(ticks)))
    rc, summary, cards = together(tmp_path, "nvlink,nvlink,nvlink")
    assert summary["link_speed"]["pairs"] == 3
    sizes = [[p["bytes"] for p in cards[i]["checks"]["nvlink"]["transfer"]["speed"]["pairs"]] for i in range(3)]
    assert sizes[0][0] == fakes.SPEED_BYTES and sizes[1][1] < fakes.SPEED_BYTES  # the first pair is full size
    assert cards[2]["checks"]["nvlink"]["transfer"]["speed"]["payload_bytes"] == min(sizes[2])
    assert "to keep this step short, the remaining pairs are timed with" in capsys.readouterr().out


def test_the_export_shows_each_pairs_speed_and_the_range_for_the_server(tmp_path):
    d = tmp_path / "lot"
    main(["--fake", "nvlink,nvlink_slow,nvlink", "--offline", "--quick", "--together", "--links", "--lot-dir", str(d)])
    out = tmp_path / "r.html"
    assert main(["--export", str(d), "--out", str(out)]) == 0
    import html as h
    import re

    t = " ".join(h.unescape(re.sub(r"<[^>]+>", " ", out.read_text())).split())
    assert "NVLink transfer speed across 3 card pairs (6 directions), measured after the load: 0.5 to 20 GiB/s (median 0.5)" in t
    assert "NVLink transfer speed, measured after the load" in t
    assert "Other card From this card to it From it to this card GPU 1 0.5 GiB/s 0.5 GiB/s GPU 2 20 GiB/s 20 GiB/s" in t
    assert "no expected value" in t or "not compared with any expected value" in t


def test_a_lot_made_before_speed_existed_still_exports_and_uploads_as_before(tmp_path, capsys):
    from gpucheck.lot import lot_request, read_lot

    rc, summary, cards = together(tmp_path, "nvlink,nvlink")
    d = tmp_path / "lot"
    body = lot_request(*read_lot(d))
    assert body["results"][0]["checks"]["nvlink"]["transfer"]["speed"]["pairs"]  # additive: inside "checks" only
    assert set(body["results"][0]) == {"schema_version", "inventory", "preflight", "config", "metrics", "findings",
                                       "samples", "aborted", "timing", "lot", "checks"}
