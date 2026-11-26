"""Reference/held-out dataset names must not appear in exported skills."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from types import SimpleNamespace

from radio_bench.build_tasks import find_split_leakage


def _spec(split: str, roles: dict[str, list[str]], input_ms: Path | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        split=split, extract_config_json=json.dumps({"roles": roles}), input_ms=input_ms
    )


def _ms_with_project(ms_path: Path, project: str) -> Path:
    import casatools

    ms_path.mkdir(parents=True)
    desc = {
        "PROJECT": {
            "valueType": "string",
            "dataManagerType": "StandardStMan",
            "dataManagerGroup": "StandardStMan",
            "option": 0,
            "maxlen": 0,
            "comment": "",
        }
    }
    tb = casatools.table()
    try:
        assert tb.create(str(ms_path / "OBSERVATION"), desc)
        tb.addrows(1)
        tb.putcol("PROJECT", [project])
    finally:
        with contextlib.suppress(Exception):
            tb.close()
        with contextlib.suppress(Exception):
            tb.done()
    return ms_path


def test_flags_reference_target_and_phase_cal(tmp_path: Path) -> None:
    (tmp_path / "skill").mkdir()
    (tmp_path / "skill" / "SKILL.md").write_text(
        "Image twhya the same way as J1037-2934.\n", encoding="utf-8"
    )
    specs = [_spec("reference", {"targets": ["TW Hya", "twhya"], "phase_cal": ["J1037-2934"]})]
    hits = find_split_leakage(specs, tmp_path)
    assert sorted(h.rsplit(": ", 1)[1] for h in hits) == ["J1037-2934", "twhya"]


def test_ignores_dev_suites_and_standard_calibrators(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_text("Use 3C286 for flux. Mosaic like 3C391.\n", encoding="utf-8")
    specs = [
        _spec("dev", {"targets": ["3C391"]}),
        _spec("held_out", {"targets": ["3C286"], "flux_cal": ["3C286"]}),
    ]
    assert find_split_leakage(specs, tmp_path) == []


def test_no_partial_token_match(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_text("J0336+32180 and PER_FIELD_710\n", encoding="utf-8")
    specs = [_spec("reference", {"targets": ["PER_FIELD_71"], "phase_cal": ["J0336+3218"]})]
    assert find_split_leakage(specs, tmp_path) == []


def test_standard_calibrator_as_target_is_exempt(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_text("Set the 3C286 flux model with setjy.\n", encoding="utf-8")
    specs = [_spec("reference", {"targets": ["3c286"], "phase_cal": ["J1310+3220"]})]
    assert find_split_leakage(specs, tmp_path) == []


def test_flags_project_code_from_input_ms(tmp_path: Path) -> None:
    ms = _ms_with_project(tmp_path / "ref.ms", "uid://evla/pdb/1072564")
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "SKILL.md").write_text("Project uid://evla/pdb/1072564 used.\n", encoding="utf-8")
    hits = find_split_leakage([_spec("reference", {"targets": ["X"]}, ms)], skills)
    assert [h.rsplit(": ", 1)[1] for h in hits] == ["uid://evla/pdb/1072564"]


def test_placeholder_project_code_is_exempt(tmp_path: Path) -> None:
    ms = _ms_with_project(tmp_path / "ref.ms", "T.B.D.")
    skills = tmp_path / "skills"
    skills.mkdir()
    (skills / "SKILL.md").write_text("Project T.B.D. here.\n", encoding="utf-8")
    assert find_split_leakage([_spec("reference", {"targets": ["X"]}, ms)], skills) == []


def test_flags_coordinate_short_alias(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_text("Image G55 and J1925 widefield.\n", encoding="utf-8")
    specs = [_spec("reference", {"targets": ["G55.7+3.4"], "phase_cal": ["J1925+2106"]})]
    hits = find_split_leakage(specs, tmp_path)
    assert sorted(h.rsplit(": ", 1)[1] for h in hits) == ["G55", "J1925"]


def test_short_alias_skips_exempt_and_too_short(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_text("Use 3C286 and G5 here.\n", encoding="utf-8")
    specs = [
        _spec(
            "reference",
            {"targets": ["G5.1+0.2", "3C286-1.0"], "flux_cal": ["3C286"]},
        )
    ]
    assert find_split_leakage(specs, tmp_path) == []


def test_scans_mcp_tools_file(tmp_path: Path) -> None:
    skills = tmp_path / "skills"
    skills.mkdir()
    tools = tmp_path / "mcp_tools_pack.json"
    tools.write_text(
        json.dumps(
            {
                "servers": {
                    "ms-inspect": [
                        {
                            "name": "ms_field_list",
                            "description": "List fields, e.g. J1925+2106.",
                            "inputSchema": {"properties": {"field": {"default": "3C286"}}},
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )
    specs = [_spec("reference", {"targets": ["3C286"], "phase_cal": ["J1925+2106"]})]
    hits = find_split_leakage(specs, skills, tools)
    assert hits == [f"{tools}: J1925+2106"]


def test_mcp_tools_file_missing_or_dev_is_clean(tmp_path: Path) -> None:
    tools = tmp_path / "mcp_tools_pack.json"
    tools.write_text('{"description": "phase cal J1925+2106"}', encoding="utf-8")
    assert find_split_leakage([_spec("dev", {"phase_cal": ["J1925+2106"]})], tmp_path, tools) == []
    specs = [_spec("reference", {"phase_cal": ["J1925+2106"]})]
    assert find_split_leakage(specs, tmp_path / "none", tmp_path / "absent.json") == []


def test_same_sha_short_and_full() -> None:
    from radio_bench.build_tasks import _same_sha

    assert _same_sha("0655f57", "0655f57abcdef")
    assert not _same_sha("0655f57", "3d8e450")
    assert not _same_sha("", "0655f57")
