"""The CLI explains what its checks establish without changing JSON consumers."""

import json
from pathlib import Path

from casim import cli


MINIMAL = Path(__file__).resolve().parents[1] / "scenarios" / "minimal"


def test_check_explains_the_selected_configuration(capsys):
    assert cli.main(["check", str(MINIMAL)]) == 0
    output = capsys.readouterr().out
    assert "No simulation was run" in output
    assert "Decision OBRSP (OBRSP): 1 pipeline(s) available" in output
    assert "Triggered by: OrderArrival" in output
    assert "Can see: order buffer; tours in planned status" in output
    assert "Can change: orders, tours[planned]" in output
    assert "Tour revision limit: from pending onward, accepts none" in output
    assert "Commits with: CommitAllPolicy" in output


def test_check_json_retains_its_decisions_shape(capsys):
    assert cli.main(["check", str(MINIMAL), "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert list(result) == ["decisions"]
    assert result["decisions"]["OBRSP"]["pipelines"] == 1


def test_check_reports_invalid_field_without_traceback(capsys):
    override = "decisions.OBRSP.scope.frozen_accepts=rebuild"
    assert cli.main(["check", str(MINIMAL), override]) == 1
    captured = capsys.readouterr()
    assert "decisions.OBRSP.scope: scope.frozen_accepts must be none or insert" in captured.err
    assert "Traceback" not in captured.err


def test_check_json_reports_invalid_field(capsys):
    override = "decisions.OBRSP.scope.frozen_accepts=rebuild"
    assert cli.main(["check", str(MINIMAL), override, "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert "scope.frozen_accepts must be none or insert" in result["error"]


def test_check_all_reports_success_and_its_limit(monkeypatch, capsys):
    monkeypatch.setattr(cli, "check_all", lambda root: [])
    assert cli.main(["check", "--all"]) == 0
    output = capsys.readouterr().out
    assert "configuration alternatives: OK" in output
    assert "No simulation was run" in output


def test_check_all_json_reports_findings(monkeypatch, capsys):
    monkeypatch.setattr(cli, "check_all", lambda root: ["sample: missing scenario.yaml"])
    assert cli.main(["check", "--all", "--json"]) == 1
    assert json.loads(capsys.readouterr().out) == {
        "findings": ["sample: missing scenario.yaml"]}
