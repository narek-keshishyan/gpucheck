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
