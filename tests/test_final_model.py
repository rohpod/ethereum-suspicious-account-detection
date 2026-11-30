"""Final model (shared by SHAP, the demo site and the write-up)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml


def test_final_model_reproduces_phase2_3() -> None:
    """Refit reproduces the recorded Phase 2.3 test metrics (skipped unless RUN_SLOW_TESTS=1)."""
    if not os.getenv("RUN_SLOW_TESTS"):
        pytest.skip("real-data test; set RUN_SLOW_TESTS=1")
    from src.final_model import load_final_model

    cfg = yaml.safe_load(Path("config/config.yaml").read_text(encoding="utf-8"))
    fm = load_final_model(cfg, check=True)
    assert fm["variant"] in {"V0", "V1", "V2", "V3"}
    assert len(fm["feature_names"]) == fm["data"]["X_test"].shape[1]
    assert not any("token" in f for f in fm["feature_names"])
