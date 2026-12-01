"""Offline checks for truthful, credential-free run manifests."""
import hashlib
import json
from pathlib import Path

import pytest

from argus.core.provenance import collect_run_manifest, describe_llm, safe_configuration
from argus.llm.client import MockClient


def test_safe_configuration_redacts_nested_secrets_and_url_credentials():
    config = {"llm": {"provider": "openai", "api_key": "sk-test-secret",
                      "base_url": "https://user:anonymous@example.test/v1?token=url-secret#credential",
                      "max_tokens": 4096},
              "nested": [{"Authorization": "Bearer private-value", "password": "test-password"},
                         {"credentials": {"other": "nested-value"}}],
              "copy": "prefix sk-test-secret suffix", "seed": 21}
    safe = safe_configuration(config)
    encoded = json.dumps(safe)
    for secret in ("sk-test-secret", "url-secret", "user:anonymous", "Bearer private-value", "test-password", "nested-value"):
        assert secret not in encoded
    assert safe["llm"]["base_url"] == "https://example.test/v1"
    assert safe["llm"]["max_tokens"] == 4096
    assert config["llm"]["api_key"] == "sk-test-secret"


def test_safe_configuration_is_plain_json_and_never_uses_object_repr():
    class CredentialObject:
        def __repr__(self):
            raise AssertionError("Unsafe repr invoked")

    config = {"unknown": CredentialObject(), "path": Path("fixture.csv"), "value": float("nan")}
    config["recursive"] = config
    safe = safe_configuration(config)
    json.dumps(safe, allow_nan=False)
    assert safe["unknown"] == "[UNSUPPORTED:CredentialObject]"
    assert safe["recursive"] == "[CYCLE]"
    assert safe["value"] is None


def test_disabled_llm_does_not_claim_configured_real_model_or_mock_calls():
    description = describe_llm(None, {"llm": {"provider": "openai", "models": {"reasoning": "configured-model"}}})
    assert description["configured_provider"] == "openai"
    assert description["configured_model"] == "configured-model"
    assert description["effective_provider"] == "disabled"
    assert description["actual_model"] is None
    assert description["call_count"] == 0
    assert description["call_count_scope"] == "no_client"


def test_mock_is_explicit_and_call_count_is_observed_without_invocation():
    client = MockClient()
    client.calls.append([{"role": "user", "content": "private prompt"}])
    description = describe_llm(client, {"llm": {"provider": "deepseek"}})
    assert description["effective_provider"] == "mock"
    assert description["client_kind"] == "mock"
    assert description["actual_model"] == "mock"
    assert description["call_count"] == 1
    assert "private prompt" not in json.dumps(description)
    assert client._idx == 0


def test_injected_identity_and_unknown_call_count_do_not_inherit_provider():
    class OfflineClient:
        model = "requested-model"
        last_model = "returned-model"

        def complete(self, *args, **kwargs):
            raise AssertionError("Model must not be invoked")

    description = describe_llm(OfflineClient(), {"llm": {"provider": "anthropic"}})
    assert description["effective_provider"] == "injected"
    assert description["actual_model"] == "returned-model"
    assert description["actual_model_source"] == "last_response"
    assert description["call_count"] is None
    assert description["call_count_reason"]


def test_manifest_completeness_hashes_output_and_no_fabricated_seed(tmp_path):
    dataset = tmp_path / "dataset.csv"
    dataset.write_bytes(b"sequence,split\nAAAA,train\nAAAT,test\n")
    artifact = tmp_path / "protocol.txt"
    artifact.write_text("Documented protocol\n")
    output = tmp_path / "report.json"
    result = collect_run_manifest(dataset, {"audit": {"threshold": 0.8}},
                                  runtime_mode="deterministic", artifacts={"protocol": artifact}, output_path=output)
    assert {"schema_version", "runtime_mode", "created_at_utc", "llm", "prompt", "dataset", "artifacts",
            "source_hashes", "config", "config_sha256", "environment", "git", "random_seed", "output_path"} <= set(result)
    assert result["dataset"]["sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert result["artifacts"]["protocol"]["sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert result["random_seed"] is None
    assert "No seed supplied" in result["random_seed_reason"]
    assert result["output_path"] == str(output)
    assert not output.exists()
    assert result["prompt"]["sha256"] and result["source_hashes"]["argus/core/provenance.py"]
    assert all(name.startswith("argus/") or name == "run_audit.py" for name in result["source_hashes"])
    assert "python_version" in result["environment"]
    assert "pandas" in result["environment"]["package_versions"]
    assert result["git"]["status"] in {"ok", "unavailable"}
    if result["git"]["status"] == "unavailable":
        assert result["git"]["reason"]
    json.dumps(result, allow_nan=False)


def test_manifest_redacts_reused_secret_and_config_hash_ignores_credentials(tmp_path):
    dataset = tmp_path / "data.csv"
    dataset.write_text("x\n1\n")
    config = {"llm": {"api_key": "private-secret-123", "provider": "mock"}}

    class SecretIdentityClient:
        model = "private-secret-123"

    manifest = collect_run_manifest(dataset, config, SecretIdentityClient(), seed=7)
    assert "private-secret-123" not in json.dumps(manifest)
    changed = collect_run_manifest(dataset, {"llm": {"api_key": "another-secret", "provider": "mock"}}, seed=7)
    assert manifest["config_sha256"] == changed["config_sha256"]
    assert manifest["random_seed"] == 7


def test_missing_input_stays_unavailable_and_invalid_seed_is_rejected(tmp_path):
    manifest = collect_run_manifest(tmp_path / "missing.csv", {})
    assert manifest["dataset"]["status"] == "unavailable"
    assert manifest["dataset"]["sha256"] is None
    assert manifest["dataset"]["reason"]
    with pytest.raises(TypeError, match="seed"):
        collect_run_manifest(tmp_path / "missing.csv", {}, seed=True)
