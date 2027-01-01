def test_config_manager_imports_and_loads_defaults(tmp_path):
    # `Any` was used in annotations without being imported -> NameError at import time.
    import config_manager

    cfg = config_manager.VideoComparatorConfig.load(tmp_path / "missing.yaml")
    assert cfg.get("axis_scoring.min_evidence_threshold") == 5.0
    assert cfg.axis_scoring.k_values["blur"] == 15.0
