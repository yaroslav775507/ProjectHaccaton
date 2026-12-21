"""Skip model-backed checks when the ignored joblib artifacts are absent."""
import pytest

from src.common import ROOT

ARTIFACTS = (
    ROOT / "artifacts" / "direction-1m-v1.joblib",
    ROOT / "artifacts" / "direction-1m-v2.joblib",
    ROOT / "artifacts" / "direction-1m-v2-flat.joblib",
)
NEED_MODELS = {
    "test_manifests_and_metrics",
    "test_complete_dry_run",
    "test_bad_windows",
    "test_envelope_and_freshness",
    "test_replay_after_restart_and_concurrent_duplicate",
    "test_model_exception",
    "test_retry_and_idempotency",
    "test_scored_service",
    "test_variant_isolation_and_no_silent_fallback",
    "test_online_offline_equivalence_on_both_sides_of_boundaries",
    "test_end_to_end_signed_examples",
    "test_frozen_results_use_same_windows_and_validation_choices",
    "test_replay_preserves_input_and_legacy_predictions",
    "test_bad_native_point_never_predicts",
    "test_stale_empty_and_untrusted_inputs",
    "test_api_on_demand_and_upstream_failure",
    "test_optional_rd_timing_fields_remain_compatible",
    "test_live_handoff_sends_once_and_rejects_duplicate",
    "test_live_smoke_inspects_mocked_api",
}


def models_ready():
    return all(path.is_file() for path in ARTIFACTS)


def pytest_collection_modifyitems(items):
    if models_ready():
        return
    skip = pytest.mark.skip(reason="requires local model artifacts")
    for item in items:
        name = getattr(item, "originalname", None) or item.name.split("[", 1)[0]
        if name in NEED_MODELS or "engine" in item.fixturenames:
            item.add_marker(skip)
