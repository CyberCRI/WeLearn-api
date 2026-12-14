import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[4]
CHART = ROOT / "k8s/welearn-api"
APPROVED = {
    "impactSync": {
        "enabled": True,
        "secretName": "impact-worker-test",
        "source": {
            "environment": "staging",
            "endpoint": "https://eu.api.smith.langchain.com",
            "projectId": "11111111-2222-4333-8444-555555555555",
            "trackingStartedAt": "2026-12-01T00:00:00Z",
        },
    }
}


@pytest.fixture
def render(tmp_path):
    executable = shutil.which(os.getenv("HELM_BINARY", "helm"))
    if not executable:
        if os.getenv("HELM_REQUIRED") == "1":
            pytest.fail("Helm is required for deployment validation")
        pytest.skip("Set HELM_BINARY or install Helm to validate worker manifests")
    # Render the exact worker template/schema/values without downloading the
    # unrelated private common chart used by the existing web Deployment.
    chart = tmp_path / "chart"
    (chart / "templates").mkdir(parents=True)
    metadata = yaml.safe_load((CHART / "Chart.yaml").read_text())
    metadata.pop("dependencies")
    (chart / "Chart.yaml").write_text(yaml.safe_dump(metadata))
    for source, target in (
        (CHART / "templates/impact-sync.yaml", chart / "templates/impact-sync.yaml"),
        (CHART / "values.schema.json", chart / "values.schema.json"),
    ):
        shutil.copyfile(source, target)

    def run(overrides=None, environment=None):
        overlay = tmp_path / "overlay.yaml"
        overlay.write_text(yaml.safe_dump(overrides or {}))
        arguments = [
            executable,
            "template",
            "impact-test",
            str(chart),
            "--values",
            str(CHART / "values.yaml"),
            "--set",
            "application.revision=unit-test",
        ]
        if environment:
            arguments += ["--values", str(CHART / f"values.{environment}.yaml")]
        return subprocess.run(
            [*arguments, "--values", str(overlay)],
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )

    return run


@pytest.mark.parametrize("environment", [None, "dev", "staging", "prod"])
def test_workers_remain_absent_in_every_checked_in_environment(render, environment):
    result = render(environment=environment)
    assert result.returncode == 0, result.stderr
    assert list(yaml.safe_load_all(result.stdout)) == []


def test_enabled_workers_are_suspended_isolated_and_bounded(render):
    result = render(APPROVED)
    assert result.returncode == 0, result.stderr
    documents = list(yaml.safe_load_all(result.stdout))
    jobs = [doc for doc in documents if doc["kind"] == "CronJob"]
    assert len(jobs) == 2
    for job in jobs:
        spec = job["spec"]
        assert spec["suspend"] is True
        assert spec["concurrencyPolicy"] == "Forbid"
        assert spec["timeZone"] == "Etc/UTC"
        batch = spec["jobTemplate"]["spec"]
        assert batch["backoffLimit"] == 2
        pod = batch["template"]["spec"]
        assert pod["restartPolicy"] == "Never"
        assert pod["automountServiceAccountToken"] is False
        assert pod["securityContext"]["runAsNonRoot"] is True
        assert "volumes" not in pod
        container = pod["containers"][0]
        assert container["image"] == "criprodprod.azurecr.io/welearn-api:unit-test"
        assert container["command"] == [
            "python",
            "-m",
            "src.app.environmental_impact.sync",
        ]
        assert "envFrom" not in container
        assert container["securityContext"]["readOnlyRootFilesystem"] is True
        assert (
            batch["template"]["metadata"]["labels"]["app.kubernetes.io/name"]
            != "welearn-api"
        )
        secrets = {
            item["name"]: item["valueFrom"]["secretKeyRef"]
            for item in container["env"]
            if "valueFrom" in item
        }
        assert set(secrets) == {"IMPACT_DATABASE_URL", "IMPACT_LANGSMITH_API_KEY"}
        assert all(value["name"] == "impact-worker-test" for value in secrets.values())
        assert "private" not in str(container["args"])
        if job["metadata"]["name"].endswith("reconciliation"):
            assert spec["schedule"] == "17 3 * * *"
            assert batch["activeDeadlineSeconds"] == 3600
            assert container["args"][-2:] == ["--reconcile-days", "7"]
        else:
            assert spec["schedule"] == "*/5 * * * *"
            assert batch["activeDeadlineSeconds"] == 900
            assert "--reconcile-days" not in container["args"]
    policy = next(doc for doc in documents if doc["kind"] == "NetworkPolicy")
    assert policy["spec"]["ingress"] == []
    assert (
        policy["spec"]["podSelector"]["matchLabels"]["app.kubernetes.io/name"]
        == "welearn-impact-sync"
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"impactSync": {"enabled": True}},
        {"impactSync": {**APPROVED["impactSync"], "suspend": "false"}},
        {
            "impactSync": {
                **APPROVED["impactSync"],
                "source": {
                    **APPROVED["impactSync"]["source"],
                    "endpoint": "https://user:secret@example.org",
                },
            }
        },
        {
            "impactSync": {
                **APPROVED["impactSync"],
                "source": {
                    **APPROVED["impactSync"]["source"],
                    "trackingStartedAt": "2026-12-01T00:00:00",
                },
            }
        },
        {
            "impactSync": {
                **APPROVED["impactSync"],
                "source": {
                    **APPROVED["impactSync"]["source"],
                    "projectId": "not-a-uuid",
                },
            }
        },
        {"impactSync": {**APPROVED["impactSync"], "reconciliation": {"days": 0}}},
        {**APPROVED, "fullName": "x" * 31},
    ],
)
def test_invalid_worker_configuration_fails_rendering(render, overrides):
    result = render(overrides)
    assert result.returncode != 0
    assert not result.stdout


def test_explicit_unsuspension_and_workspace_are_rendered(render):
    result = render(
        {
            "impactSync": {
                **APPROVED["impactSync"],
                "suspend": False,
                "source": {
                    **APPROVED["impactSync"]["source"],
                    "workspaceId": "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
                },
            }
        }
    )
    assert result.returncode == 0, result.stderr
    for doc in yaml.safe_load_all(result.stdout):
        if doc["kind"] == "CronJob":
            assert doc["spec"]["suspend"] is False
            assert (
                "--workspace-id"
                in doc["spec"]["jobTemplate"]["spec"]["template"]["spec"]["containers"][
                    0
                ]["args"]
            )
