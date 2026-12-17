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
