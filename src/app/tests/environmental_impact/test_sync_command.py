import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.app.environmental_impact import sync as command
from src.app.environmental_impact.domain.synchronization import (
    ImpactSyncError,
    SyncCounts,
    SyncResult,
)

ARGS = [
    "--environment",
    "test",
    "--project-id",
    "11111111-2222-4333-8444-555555555555",
    "--endpoint",
    "https://eu.api.smith.langchain.com",
    "--tracking-start",
    "2026-12-01T00:00:00Z",
]
READER = "src.app.environmental_impact.infra.langsmith_reader.LangSmithImpactReader"
SYNC = "src.app.environmental_impact.services.synchronization.synchronize_once"


@pytest.fixture(autouse=True)
def credentials(monkeypatch):
    monkeypatch.setenv(
        "IMPACT_DATABASE_URL", "postgresql://user:private-db-key@db.invalid/impact"
    )
    monkeypatch.setenv("IMPACT_LANGSMITH_API_KEY", "private-source-key")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")


@pytest.mark.parametrize(
    "extra",
    [
        ["--batch-size", "0"],
        ["--overlap-minutes", "-1"],
        ["--settlement-minutes", "-1"],
        ["--reconcile-days", "0"],
        ["--tracking-start", "2026-12-01T00:00:00"],
        ["--reconcile-from", "2026-12-01T00:00:00Z"],
        [
            "--reconcile-days",
            "7",
            "--reconcile-from",
            "2026-12-01T00:00:00Z",
            "--reconcile-before",
            "2026-12-02T00:00:00Z",
        ],
    ],
)
def test_invalid_options_fail_without_database_or_reader(extra, capsys):
    with patch.object(command, "create_engine") as engine, patch(READER) as reader:
        assert command.main(ARGS + extra) == 1
    engine.assert_not_called()
    reader.assert_not_called()
    captured = capsys.readouterr()
    assert not captured.out
    assert json.loads(captured.err) == {
        "status": "failed",
        "code": "invalid_configuration",
    }


def test_help_needs_neither_credentials_nor_connections(monkeypatch, capsys):
    monkeypatch.delenv("IMPACT_DATABASE_URL")
    monkeypatch.delenv("IMPACT_LANGSMITH_API_KEY")
    with patch.object(command, "create_engine") as engine:
        with pytest.raises(SystemExit) as result:
            command.main(["--help"])
    assert result.value.code == 0
    engine.assert_not_called()
    assert "Synchronize approved LangSmith impacts once" in capsys.readouterr().out


def test_success_closes_owned_resources_and_outputs_only_bounded_summary(capsys):
    result = SyncResult(
        status="no_work",
        mode="incremental",
        window=None,
        processed_through=None,
        counts=SyncCounts(),
    )
    with patch.object(command, "create_engine") as engine, patch(READER) as reader:
        with patch(SYNC, new_callable=AsyncMock, return_value=result) as synchronize:
            assert command.main(ARGS) == 0
    assert engine.call_args.args[0].drivername == "postgresql+psycopg"
    assert engine.call_args.kwargs["hide_parameters"] is True
    engine.return_value.dispose.assert_called_once()
    reader.return_value.__aexit__.assert_awaited_once()
    assert reader.call_args.kwargs["api_key"].get_secret_value() == "private-source-key"
    assert synchronize.await_args.kwargs["as_of"].tzinfo is not None
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report.pop("environment") == "test"
    assert report.pop("reported_at")
    assert report.pop("sync_lag_seconds") is None
    assert report == result.model_dump(mode="json")
    assert not captured.err
    assert "private" not in captured.out


@pytest.mark.parametrize(
    "code,exit_code", [("source_locked", 75), ("database_error", 1)]
)
def test_worker_failure_is_nonzero_and_never_exposes_secrets(code, exit_code, capsys):
    with patch.object(command, "create_engine") as engine, patch(READER) as reader:
        with patch(SYNC, new_callable=AsyncMock, side_effect=ImpactSyncError(code)):
            assert command.main(ARGS) == exit_code
    engine.return_value.dispose.assert_called_once()
    reader.return_value.__aexit__.assert_awaited_once()
    captured = capsys.readouterr()
    assert not captured.out
    assert json.loads(captured.err) == {"status": "failed", "code": code}
    assert "private" not in captured.err


def test_env_file_cannot_supply_job_credentials(tmp_path):
    (tmp_path / ".env").write_text(
        "IMPACT_DATABASE_URL=postgresql://private-db-key@db.invalid/impact\n"
        "IMPACT_LANGSMITH_API_KEY=private-source-key\n"
    )
    root = Path(__file__).resolve().parents[4]
    completed = subprocess.run(
        [sys.executable, "-m", "src.app.environmental_impact.sync", *ARGS],
        cwd=tmp_path,
        env={"PATH": os.environ["PATH"], "PYTHONPATH": str(root)},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 1
    assert not completed.stdout
    assert json.loads(completed.stderr) == {
        "status": "failed",
        "code": "missing_job_credentials",
    }


def test_cancellation_has_a_bounded_nonzero_report_and_closes_resources(capsys):
    with patch.object(command, "create_engine") as engine, patch(READER) as reader:
        with patch(SYNC, new_callable=AsyncMock, side_effect=asyncio.CancelledError):
            assert command.main(ARGS) == 130
    engine.return_value.dispose.assert_called_once()
    reader.return_value.__aexit__.assert_awaited_once()
    captured = capsys.readouterr()
    assert not captured.out
    assert json.loads(captured.err) == {"status": "failed", "code": "cancelled"}


def test_sigterm_cancels_the_worker_in_an_isolated_process():
    code = """
import asyncio
import os
import signal
from unittest.mock import patch
from src.app.environmental_impact import sync as command
async def waiting_job(*args, **kwargs):
    asyncio.get_running_loop().call_soon(os.kill, os.getpid(), signal.SIGTERM)
    await asyncio.sleep(60)
with patch.object(command, "create_engine"):
    with patch("src.app.environmental_impact.infra.langsmith_reader.LangSmithImpactReader"):
        with patch("src.app.environmental_impact.services.synchronization.synchronize_once", waiting_job):
            raise SystemExit(command.main(ARGS))
"""
    completed = subprocess.run(
        [sys.executable, "-c", f"ARGS = {ARGS!r}\n{code}"],
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert completed.returncode == 130
    assert not completed.stdout
    assert json.loads(completed.stderr) == {"status": "failed", "code": "cancelled"}
