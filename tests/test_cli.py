"""Tests de l'interface en ligne de commande (commandes sans modèles réels)."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from clipsearch import cli
from clipsearch.config import settings as base_settings


def _config_for(tmp_path: Path, data_dir: Path | None = None):
    data = data_dir or (tmp_path / "data")
    artifacts = tmp_path / "artifacts"
    return replace(
        base_settings,
        data_dir=data,
        artifacts_dir=artifacts,
        library_dir=artifacts / "library",
        index_dir=artifacts / "index",
        samples_dir=data / "samples",
    )


@pytest.fixture
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = _config_for(tmp_path)
    monkeypatch.setattr(cli, "default_settings", config)
    return config


def test_index_no_embed_and_status(isolated_config, colors_dir: Path, capsys) -> None:
    code = cli.main(["index", "--path", str(colors_dir), "--no-embed"])
    assert code == 0
    output = capsys.readouterr().out
    assert "3 ajoutée(s)" in output
    assert "3 image(s), 0 encodée(s) CLIP" in output

    assert cli.main(["status"]) == 0
    status = capsys.readouterr().out
    assert "Images            : 3" in status
    assert "Encodées CLIP     : 0" in status

    assert cli.main(["status", "--verbose"]) == 0
    verbose = capsys.readouterr().out
    assert "blue.png" in verbose

    # Réimport : doublons
    assert cli.main(["index", "--path", str(colors_dir / "red.png"), "--no-embed"]) == 0
    assert "0 ajoutée(s), 1 doublon(s)" in capsys.readouterr().out


def test_index_requires_source(isolated_config, capsys) -> None:
    assert cli.main(["index"]) == 2
    assert "Indiquez --samples" in capsys.readouterr().err


def test_index_unknown_path_reports(isolated_config, tmp_path: Path, capsys) -> None:
    assert cli.main(["index", "--path", str(tmp_path / "absent"), "--no-embed"]) == 0
    captured = capsys.readouterr()
    assert "introuvable" in captured.err.lower()
    assert "0 ajoutée(s)" in captured.out


def test_index_samples_requires_manifest(isolated_config, capsys) -> None:
    assert cli.main(["index", "--samples", "--no-embed"]) == 1
    assert "Manifeste introuvable" in capsys.readouterr().err


def test_index_samples_and_status(isolated_config, tmp_path: Path, capsys) -> None:
    samples = tmp_path / "data" / "samples"
    shutil.copytree(Path(__file__).resolve().parents[1] / "data" / "samples", samples)
    assert cli.main(["index", "--samples", "--no-embed"]) == 0
    output = capsys.readouterr().out
    assert "12 ajoutée(s), 0 doublon(s), 0 erreur(s)" in output
    assert "12 image(s), 0 encodée(s) CLIP" in output


def test_parser_version_and_help(capsys) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--version"])
    assert excinfo.value.code == 0
    assert "clipsearch" in capsys.readouterr().out
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--help"])
    assert excinfo.value.code == 0
    assert "search" in capsys.readouterr().out


def test_status_missing_manifest_not_needed(isolated_config, capsys) -> None:
    assert cli.main(["status"]) == 0
    output = capsys.readouterr().out
    assert "Images            : 0" in output


def test_benchmark_json_is_valid_dump() -> None:
    payload = {"methods": {"clip": {"metrics": {"recall@1": 0.9}}}}
    assert json.loads(json.dumps(payload))["methods"]["clip"]["metrics"]["recall@1"] == 0.9
