"""The gpucheck version that made a result is written to the local files, for the exported
report, and is never uploaded: an upload contains what it contained before the field existed."""

import json

from gpucheck.cli import main
from gpucheck.lot import lot_request, read_lot
from gpucheck.resultjson import for_upload

from test_lot_upload import server  # noqa: F401  (the local test server fixture)
from test_upload_saved import RUN_OK


def test_for_upload_drops_only_the_version_and_leaves_the_result_untouched():
    result = {"schema_version": "1", "timing": {"started_utc": "a", "ended_utc": "b", "settle_s": None,
                                                "gpucheck_version": "0.4.0"}, "metrics": {"x": 1}}
    sent = for_upload(result)
    assert sent == {"schema_version": "1", "timing": {"started_utc": "a", "ended_utc": "b", "settle_s": None},
                    "metrics": {"x": 1}}
    assert result["timing"]["gpucheck_version"] == "0.4.0"  # the caller's dict is not changed


def test_for_upload_passes_other_shapes_through():
    assert for_upload({"schema_version": "1"}) == {"schema_version": "1"}
    assert for_upload({"timing": "odd"}) == {"timing": "odd"}
    old = {"timing": {"started_utc": "a", "ended_utc": "b", "settle_s": 3.0}}
    assert for_upload(old) == old


def test_a_single_upload_does_not_carry_the_version(server, tmp_path):  # noqa: F811
    out = tmp_path / "r.json"
    server["body"] = json.dumps(RUN_OK).encode()
    main(["--fake", "healthy", "--quick", "--json", str(out), "--yes-upload", "--server", server["url"]])
    saved = json.loads(out.read_text())
    assert saved["timing"]["gpucheck_version"]
    sent = json.loads(server["requests"][0][2])
    assert "gpucheck_version" not in sent["timing"]
    saved["timing"].pop("gpucheck_version")
    assert sent == saved


def test_upload_saved_does_not_carry_the_version_and_does_not_change_the_file(server, tmp_path):  # noqa: F811
    out = tmp_path / "r.json"
    main(["--fake", "healthy", "--quick", "--offline", "--json", str(out)])
    before = out.read_bytes()
    server["body"] = json.dumps(RUN_OK).encode()
    assert main(["--upload-saved", str(out), "--server", server["url"]]) == 0
    assert b"gpucheck_version" not in server["requests"][0][2] and out.read_bytes() == before


def test_a_lot_upload_and_its_dry_run_do_not_carry_the_version(tmp_path, capsys):
    d = tmp_path / "lot"
    main(["--fake", "healthy,healthy", "--quick", "--offline", "--lot-dir", str(d)])
    assert json.loads((d / "gpu0.json").read_text())["timing"]["gpucheck_version"]
    body = lot_request(*read_lot(d))
    assert all("gpucheck_version" not in r["timing"] for r in body["results"])
    capsys.readouterr()
    main(["--fake", "healthy,healthy", "--quick", "--dry-run", "--lot-dir", str(tmp_path / "lot2")])
    assert "gpucheck_version" not in capsys.readouterr().out


def test_a_single_dry_run_prints_what_would_be_sent(tmp_path, capsys):
    main(["--fake", "healthy", "--quick", "--dry-run", "--json", str(tmp_path / "r.json")])
    assert "gpucheck_version" not in capsys.readouterr().out
    assert "gpucheck_version" in (tmp_path / "r.json").read_text()


def test_the_run_id_is_that_of_what_is_uploaded_so_local_and_server_ids_agree():
    """The server computes a run's ID from the body it receives. With the version left out of
    the upload, lot.json's IDs stopped matching the result pages (0.4.0 and 0.4.1); the
    server's end-to-end test caught it."""
    from gpucheck.resultjson import run_id

    result = {"schema_version": "1", "metrics": {"x": 1},
              "timing": {"started_utc": "a", "ended_utc": "b", "settle_s": None, "gpucheck_version": "0.4.2"}}
    assert run_id(result) == run_id(for_upload(result))
    other = {**result, "timing": {**result["timing"], "gpucheck_version": "9.9.9"}}
    assert run_id(other) == run_id(result)
    assert run_id({**result, "metrics": {"x": 2}}) != run_id(result)  # everything else still counts


def test_a_lot_made_by_0_4_0_whose_ids_covered_the_version_still_reads(tmp_path):
    """Lots written by 0.4.0 and 0.4.1 hold IDs computed over the whole file."""
    import hashlib

    from gpucheck.resultjson import canonical_dumps

    d = tmp_path / "lot"
    main(["--fake", "healthy,healthy", "--quick", "--offline", "--lot-dir", str(d)])
    s = json.loads((d / "lot.json").read_text())
    for c in s["cards"]:
        whole = canonical_dumps(json.loads((d / c["file"]).read_text()))
        c["run_id"] = hashlib.sha256(whole.encode()).hexdigest()[:16]
    (d / "lot.json").write_text(json.dumps(s))
    summary, results = read_lot(d)
    assert len(results) == 2
    # and a card file changed after the run is still refused
    p = d / "gpu0.json"
    data = json.loads(p.read_text()); data["metrics"]["sustained_tflops"] = 1.0
    p.write_text(json.dumps(data))
    import pytest
    with pytest.raises(ValueError, match="was changed after the run"):
        read_lot(d)
