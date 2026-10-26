"""The CLI contract: schemas are valid, the examples validate, invalid inputs are rejected with a JSON error."""

from __future__ import annotations

import json
import re
from pathlib import Path

import jsonschema
import pytest

from crax import cli

from cli_support import ELL, TINY_PROTOCOL, run_cli

REPO = Path(__file__).resolve().parents[2]
EXAMPLES = sorted((REPO / "agents" / "examples").glob("*.json"))


def test_schemas_are_valid_json_schema():
    store = cli.load_schema_store()
    assert store is not None and len(store) == 9
    for schema in store.values():
        jsonschema.Draft202012Validator.check_schema(schema)


@pytest.mark.parametrize("path", EXAMPLES, ids=[p.name for p in EXAMPLES])
def test_examples_validate(path):
    data = json.loads(path.read_text())
    assert cli.validate(data["command"], data) == []


def test_console_script_declared():
    text = (REPO / "pyproject.toml").read_text()
    assert re.search(r'^crax\s*=\s*"crax\.cli:main"', text, re.M)


def test_version(capsys):
    assert cli.main(["--version"]) == 0
    import crax
    assert capsys.readouterr().out.strip() == crax.__version__


def test_missing_phase_field_length_is_rejected(tmp_path, tiny_designs):
    data = {"design": {"path": tiny_designs["grid"]}, "model": {}, "realizations": {"set": "deterministic"},
            "protocol": TINY_PROTOCOL, "loading": {"direction_deg": 0}}
    code, out = run_cli(["simulate"], tmp_path, data)
    assert code == 1 and out["status"] == "error" and out["error"]["type"] == "validation"
    assert "phase_field_length" in out["error"]["message"]


def test_unknown_field_is_rejected(tmp_path, tiny_designs):
    data = {"design": {"path": tiny_designs["grid"]}, "model": {"phase_field_length": ELL, "ell": 0.1},
            "realizations": {"set": "deterministic"}, "protocol": TINY_PROTOCOL, "loading": {"direction_deg": 0}}
    code, out = run_cli(["simulate"], tmp_path, data)
    assert code == 1 and out["error"]["path"].startswith("$['model']")


def test_certify_refuses_a_protocol_without_opt_in(tmp_path, tiny_designs):
    data = {"design": {"path": tiny_designs["grid"]}, "references": [{"path": tiny_designs["stripes"]}],
            "mode": "uniaxial", "protocol": {"name": "optimization"}}
    code, out = run_cli(["certify"], tmp_path, data)
    assert code == 1 and out["status"] == "error"


def test_missing_design_is_reported(tmp_path):
    data = {"design": {"name": "no_such_design"}, "model": {"phase_field_length": ELL},
            "realizations": {"set": "deterministic"}, "protocol": TINY_PROTOCOL, "loading": {"direction_deg": 0}}
    code, out = run_cli(["simulate"], tmp_path, data)
    assert code == 1 and out["error"]["type"] == "design_not_found"


def test_validate_only(tmp_path):
    code, out = run_cli(["simulate", "--validate-only"], tmp_path,
                        json.loads((REPO / "agents" / "examples" / "simulate.json").read_text()))
    assert code == 0 and out["valid"] is True
