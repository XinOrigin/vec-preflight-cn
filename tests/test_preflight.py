"""Tests for vec-preflight-cn covering validator, skill-score math, evidence checks, and real veckit samples."""
from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from vec_preflight.cli import main as cli_main
from vec_preflight.cli import run_rescaled_score
from vec_preflight.evidence import validate_evidence_bundle
from vec_preflight.skill_score import compute_metric_skill, rescale_panel_to_skill
from vec_preflight.validator import validate_h5ad

VECKIT_DIR = Path(__file__).resolve().parents[2] / "veckit"


def _make_h5ad(
    path: Path,
    X: np.ndarray,
    genes: list[str] | None = None,
    dtype=np.float32,
    *,
    spatial_key: str | None = None,
    coords: np.ndarray | None = None,
) -> Path:
    n_obs, n_vars = X.shape
    adata = ad.AnnData(X=X.astype(dtype))
    adata.var_names = genes if genes is not None else [f"G{i}" for i in range(n_vars)]
    adata.obs["celltype"] = [f"ct_{i % 3}" for i in range(n_obs)]
    if spatial_key is not None and coords is not None:
        adata.obsm[spatial_key] = coords.astype(np.float32)
    adata.write_h5ad(path)
    return path


def test_validator_passes_clean_t1_and_t2(tmp_path: Path):
    rng = np.random.default_rng(42)
    ref_x = np.log1p(rng.poisson(2.0, size=(30, 12)).astype(np.float32))
    pred_x = np.log1p(rng.poisson(2.2, size=(30, 12)).astype(np.float32))
    coords = rng.normal(size=(30, 3)).astype(np.float32)

    ref_p = _make_h5ad(tmp_path / "ref.h5ad", ref_x, spatial_key="spatial_3D", coords=coords)
    pred_p = _make_h5ad(tmp_path / "pred.h5ad", pred_x, spatial_key="spatial_3D", coords=coords + 0.1)

    r1 = validate_h5ad(pred_p, "T1", ref_p)
    assert r1.ok, r1.to_dict()
    assert r1.summary["fail_count"] == 0

    r2 = validate_h5ad(pred_p, "T2", ref_p)
    assert r2.ok, r2.to_dict()
    assert any(c.name == "spatial_3D_valid" and c.status == "PASS" for c in r2.checks)


def test_validator_rejects_negative_nan_collapsed_and_wrong_spatial_key(tmp_path: Path):
    rng = np.random.default_rng(7)
    bad_x = rng.normal(size=(20, 8)).astype(np.float32)  # has negatives
    bad_x[0, 0] = np.nan
    coords = rng.normal(size=(20, 3)).astype(np.float32)
    p = _make_h5ad(tmp_path / "bad.h5ad", bad_x, spatial_key="spatial", coords=coords)

    rep = validate_h5ad(p, "T2")
    assert not rep.ok
    failed = {c.name for c in rep.checks if c.status == "FAIL"}
    assert {"matrix_finite", "matrix_nonnegative", "spatial_3D_present"} <= failed

    # Collapsed population (identical cells) must fail
    const_x = np.ones((15, 8), dtype=np.float32)
    p_const = _make_h5ad(tmp_path / "const.h5ad", const_x)
    rep_const = validate_h5ad(p_const, "T1")
    assert not rep_const.ok
    assert any(c.name == "population_variance" and c.status == "FAIL" for c in rep_const.checks)


def test_validator_detects_raw_counts_and_gene_order_mismatch(tmp_path: Path):
    rng = np.random.default_rng(1)
    genes = [f"G{i}" for i in range(10)]
    ref_x = np.log1p(rng.integers(0, 50, size=(25, 10)).astype(np.float32))
    raw_x = rng.integers(0, 80, size=(25, 10)).astype(np.float32)
    raw_x[0, 0] = 63.0

    ref_p = _make_h5ad(tmp_path / "ref.h5ad", ref_x, genes=genes)
    raw_p = _make_h5ad(tmp_path / "raw.h5ad", raw_x, genes=list(reversed(genes)))

    rep_strict = validate_h5ad(raw_p, "T1", ref_p, allow_reorder=False)
    assert not rep_strict.ok
    assert any(c.name == "gene_panel_alignment" and c.status == "FAIL" for c in rep_strict.checks)
    assert any(c.name == "normalization_scale" and c.status == "WARN" for c in rep_strict.checks)

    rep_reord = validate_h5ad(raw_p, "T1", ref_p, allow_reorder=True)
    assert rep_reord.ok
    assert any(c.name == "gene_panel_alignment" and c.status == "WARN" for c in rep_reord.checks)


def test_skill_score_anchors_and_edge_cases():
    # Higher-is-better: floor=0.0, ceiling=0.8 -> value=0.0 gives 0.5, value=0.8 gives 1.0, >ceiling clips to 1.0
    assert compute_metric_skill(0.0, 0.0, 0.8, direction="higher") == pytest.approx(0.5)
    assert compute_metric_skill(0.8, 0.0, 0.8, direction="higher") == pytest.approx(1.0)
    assert compute_metric_skill(0.95, 0.0, 0.8, direction="higher") == pytest.approx(1.0)
    assert compute_metric_skill(None, 0.0, 0.8, direction="higher") == 0.0
    assert compute_metric_skill(float("nan"), 0.0, 0.8, direction="higher") == 0.0

    # Lower-is-better with take_abs (signed log ratios): -0.2 and +0.2 are equally distant from 0
    assert compute_metric_skill(-0.2, 0.2, 0.0, direction="lower", take_abs=True) == pytest.approx(0.5)
    assert compute_metric_skill(0.0, 0.2, 0.0, direction="lower", take_abs=True) == pytest.approx(1.0)

    # Panel rescaling: floor itself must score 50.00 across all T1 groups
    floor = {"de_score": 0.0, "de_direction": 0.0, "mmd_u": 0.10, "energy_distance": 0.40, "variogram": 0.005}
    ceil = {"de_score": 0.6, "de_direction": 0.8, "mmd_u": 0.01, "energy_distance": 0.05, "variogram": 0.001}
    res_floor = rescale_panel_to_skill("T1", floor, floor, ceil)
    assert res_floor["official_skill_100"] == pytest.approx(50.0)
    assert res_floor["beats_floor"] is False
    assert res_floor["warnings"] == []
    res_ceil = rescale_panel_to_skill("T1", ceil, floor, ceil)
    assert res_ceil["official_skill_100"] == pytest.approx(100.0)
    assert res_ceil["beats_floor"] is True

    # Inverted ceiling (e.g. tiny subsample where split-half mmd_u > floor mmd_u) is flagged and excluded
    ceil_inv = {**ceil, "mmd_u": 0.25}
    res_inv = rescale_panel_to_skill("T1", floor, floor, ceil_inv)
    assert res_inv["per_metric"]["mmd_u"]["anchor_status"] == "inverted"
    assert res_inv["per_metric"]["mmd_u"]["skill_100"] is None
    assert res_inv["official_skill_100"] == pytest.approx(35.0)
    assert res_inv["group_scores_100"]["cell_state_distribution"] == 0.0
    assert res_inv["complete"] is False
    assert res_inv["beats_floor"] is False
    assert len(res_inv["warnings"]) == 1


def test_evidence_bundle_validation(tmp_path: Path):
    # Only 1 kind -> FAIL
    d1 = tmp_path / "ev_one"
    d1.mkdir()
    (d1 / "prompts.txt").write_text("Initial user prompt\n", encoding="utf-8")
    r1 = validate_evidence_bundle(d1, framework="claude-code", model_version="claude-opus-4-7")
    assert not r1.ok

    # 2 valid kinds -> PASS with warning about optional 3rd
    (d1 / "trajectory.jsonl").write_text('{"step": 1, "action": "train"}\n', encoding="utf-8")
    r2 = validate_evidence_bundle(d1, framework="claude-code", model_version="claude-opus-4-7")
    assert r2.ok
    assert r2.warnings == []

    # Secret leak -> FAIL
    (d1 / "harness_run.py").write_text('KEY = "ghp_1234567890abcdefghij1234567890"\n', encoding="utf-8")
    r3 = validate_evidence_bundle(d1, framework="claude-code", model_version="claude-opus-4-7")
    assert not r3.ok
    assert any("github_pat" in msg for msg in r3.issues)


def test_evidence_word_tokens_and_log_secret_scan(tmp_path: Path):
    d = tmp_path / "ev"
    d.mkdir()
    (d / "prompts.txt").write_text("p\n", encoding="utf-8")
    (d / "catalog.md").write_text("x\n", encoding="utf-8")
    assert not validate_evidence_bundle(d).ok
    (d / "session.log").write_text("k=sk-" + "A" * 24 + "\n", encoding="utf-8")
    r = validate_evidence_bundle(d, framework="claude-code", model_version="claude-opus-4-7")
    assert "session.log" in r.detected_kinds["trajectory"]
    assert any("openai_key" in m and "session.log" in m for m in r.issues)


@pytest.mark.parametrize("board", [
    "T1:val", "T2:embryo:val_interp", "T2:heart:val_extrap", "T2:heart:val_interp",
    "T3:gata4", "T1:test", "T2:heart:test_extrap", "T2:embryo:test_interp", "T3:bcatenin",
])
def test_all_official_board_contracts(tmp_path: Path, board: str):
    from scipy import sparse

    from vec_preflight.validator import BOARD_SPECS

    def board_matrix(n_obs, n_genes):
        rows = np.repeat(np.arange(n_obs), 2)
        cols = np.tile([0, n_genes - 1], n_obs)
        values = np.column_stack([np.ones(n_obs), 1 + np.arange(n_obs) / n_obs]).ravel().astype(np.float32)
        return sparse.csr_matrix((values, (rows, cols)), shape=(n_obs, n_genes))

    spec = BOARD_SPECS[board]
    task = board.split(":")[0]
    n_obs = spec["min_cells"]
    n_genes = spec["genes"]
    rng = np.random.default_rng(5)
    X = board_matrix(n_obs, n_genes)
    coords = rng.random((n_obs, 3), dtype=np.float32)
    path = _make_h5ad(
        tmp_path / f"{board.replace(':', '_')}.h5ad", X,
        spatial_key="spatial_3D" if task != "T1" else None, coords=coords,
    )
    report = validate_h5ad(path, task, board=board)
    assert report.ok, report.to_dict()
    assert next(c for c in report.checks if c.name == "board_id").detail["n_genes"] == n_genes

    high_n = spec["max_cells"] + 1
    high = _make_h5ad(
        tmp_path / "high.h5ad", board_matrix(high_n, n_genes),
        spatial_key="spatial_3D" if task != "T1" else None,
        coords=rng.random((high_n, 3), dtype=np.float32),
    )
    bad = validate_h5ad(high, task, board=board)
    assert any(c.name == "board_cell_count" and c.status == "FAIL" for c in bad.checks)

    low = _make_h5ad(
        tmp_path / "low.h5ad", board_matrix(n_obs - 1, n_genes),
        spatial_key="spatial_3D" if task != "T1" else None,
        coords=rng.random((n_obs - 1, 3), dtype=np.float32),
    )
    assert any(c.name == "board_cell_count" and c.status == "FAIL" for c in validate_h5ad(low, task, board=board).checks)


def test_board_embryo_exceptions_panel_and_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from vec_preflight.validator import BOARD_SPECS

    rng = np.random.default_rng(2)
    genes = [f"G{i}" for i in range(498)]
    panel = tmp_path / "T2__embryo__val_interp.genes.txt"
    panel.write_text("\n".join(genes) + "\n", encoding="utf-8")
    path = _make_h5ad(
        tmp_path / "embryo.h5ad", rng.random((583, 498), dtype=np.float32), genes=genes,
        spatial_key="spatial_3D", coords=rng.random((583, 3), dtype=np.float32),
    )
    assert validate_h5ad(path, "T2", board="T2:embryo:val_interp", genes_panel=panel).ok
    wrong = _make_h5ad(tmp_path / "wrong.h5ad", rng.random((583, 497), dtype=np.float32), genes=genes[:-1])
    report = validate_h5ad(wrong, "T2", board="T2:embryo:val_interp", genes_panel=panel)
    assert any(c.name == "board_gene_count" and c.status == "FAIL" for c in report.checks)
    assert any(c.name == "board_panel" and c.status == "FAIL" for c in report.checks)
    reordered = _make_h5ad(
        tmp_path / "reordered.h5ad", rng.random((583, 498), dtype=np.float32), genes=list(reversed(genes)),
        spatial_key="spatial_3D", coords=rng.random((583, 3), dtype=np.float32),
    )
    assert any(c.name == "board_panel" and c.status == "FAIL" for c in validate_h5ad(
        reordered, "T2", board="T2:embryo:val_interp", genes_panel=panel,
    ).checks)

    original_stat = Path.stat

    def fake_stat(self, *args, **kwargs):
        if self == path:
            import os
            return os.stat_result((0o100644, 0, 0, 1, 0, 0, 1200 * 1000 * 1000 + 1, 0, 0, 0))
        return original_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fake_stat)
    assert any(c.name == "file_size" and c.status == "FAIL" for c in validate_h5ad(path, "T1").checks)
    assert BOARD_SPECS["T2:embryo:test_interp"]["genes"] == 497


def test_board_cli_validation(tmp_path: Path, capsys):
    from scipy import sparse
    X = sparse.csr_matrix((np.ones(1000, dtype=np.float32), (np.arange(1000), np.arange(1000))), shape=(1000, 32285))
    path = _make_h5ad(tmp_path / "t1.h5ad", X)
    assert cli_main(["check", "--task", "T1", "--board", "T1:val", "--input", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["summary"]["fail_count"] == 0
    assert cli_main(["check", "--task", "T2", "--board", "T1:val", "--input", str(path)]) != 0


def test_evidence_requires_trajectory_supports_other_and_metadata(tmp_path: Path):
    d = tmp_path / "ev"
    d.mkdir()
    (d / "metadata.json").write_text('{"framework": "claude-code", "model_version": "claude-opus-4-7"}', encoding="utf-8")
    (d / ".env").write_text("ghp_" + "A" * 24 + "\n", encoding="utf-8")
    (d / "prompts.txt").write_text("p\n", encoding="utf-8")
    (d / "harness.py").write_text("pass\n", encoding="utf-8")
    report = validate_evidence_bundle(d)
    assert not report.ok
    assert any("mandatory trajectory" in m for m in report.issues)
    assert not any("Missing" in m for m in report.issues)
    assert any(".env" in m and "github_pat" in m for m in report.issues)
    (d / ".env").unlink()
    (d / "trajectory.jsonl").write_text('{"step": 1}\n', encoding="utf-8")
    assert validate_evidence_bundle(d).ok
    for name in ("prompts.txt", "harness.py"):
        (d / name).unlink()
    (d / "other_notes.txt").write_text("notes\n", encoding="utf-8")
    assert validate_evidence_bundle(d).ok
    (d / "metadata.json").unlink()
    assert not validate_evidence_bundle(d).ok
    assert validate_evidence_bundle(d, framework="f", model_version="m").ok
    (d / "credentials.pem").write_text("placeholder\n", encoding="utf-8")
    report = validate_evidence_bundle(d)
    assert not report.ok
    assert any("Credential file" in m for m in report.issues)


def test_evidence_missing_metadata_and_size_limits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import vec_preflight.evidence as ev

    d = tmp_path / "ev"
    d.mkdir()
    (d / "trajectory.log").write_text("trace\n", encoding="utf-8")
    (d / "prompts.txt").write_text("prompt\n", encoding="utf-8")
    report = ev.validate_evidence_bundle(d)
    assert any("framework" in m for m in report.issues)
    assert any("model version" in m for m in report.issues)
    original_stat = Path.stat
    sizes = {"trajectory.log": ev.MAX_FILE_BYTES, "prompts.txt": 1}

    def fake_stat(self, *args, **kwargs):
        if self.name in sizes:
            import os
            return os.stat_result((0o100644, 0, 0, 1, 0, 0, sizes[self.name], 0, 0, 0))
        return original_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", fake_stat)
    assert ev.validate_evidence_bundle(d, framework="f", model_version="m").ok
    sizes["trajectory.log"] = ev.MAX_FILE_BYTES + 1
    assert any("200 MiB" in m for m in ev.validate_evidence_bundle(d, framework="f", model_version="m").issues)
    sizes["trajectory.log"] = ev.MAX_TOTAL_BYTES
    assert any("2 GiB" in m for m in ev.validate_evidence_bundle(d, framework="f", model_version="m").issues)
    metadata = d / "metadata.json"
    metadata.write_text('{"framework": "f", "model_version": "m", "token": "sk-' + "A" * 24 + '"}', encoding="utf-8")
    report = ev.validate_evidence_bundle(d, framework="f", model_version="m")
    assert any("metadata.json" in m and "openai_key" in m for m in report.issues)


def test_official_t2_t3_weight_parity():
    weights = {
        "T2": {
            "de_score": 0.125, "de_direction": 0.125, "mmd_u": 0.15, "variogram": 0.10,
            "d2_shape": 0.25 / 3, "occupancy_dice": 0.25 / 3,
            "scale_log_ratio": 0.25 / 3, "neighborhood_mmd": 0.25,
        },
        "T3": {
            "de_score": 0.30, "de_direction": 0.25, "severity_slope": 0.25,
            "mmd_u": 0.12, "variogram": 0.08,
        },
    }
    for task, expected in weights.items():
        floor = {metric: 0.0 for metric in expected}
        ceil = {metric: 1.0 for metric in expected}
        for metric in ("mmd_u", "variogram", "d2_shape", "scale_log_ratio", "neighborhood_mmd"):
            if metric in expected:
                floor[metric], ceil[metric] = 1.0, 0.0
        if "severity_slope" in expected:
            floor["severity_slope"] = -1.0
            ceil["severity_slope"] = 0.0
        result = rescale_panel_to_skill(task, floor, floor, ceil)
        assert result["weights_source"] == "official"
        assert result["official_skill_100"] == pytest.approx(50.0)
        assert set(result["per_metric"]) == set(expected)
        for metric in expected:
            result = rescale_panel_to_skill(task, {**ceil, metric: floor[metric]}, floor, ceil)
            assert result["official_skill_100"] == pytest.approx(100 - 50 * expected[metric], abs=0.02)


@pytest.mark.skipif(not (VECKIT_DIR / "data" / "sample_8.5.h5ad").exists(), reason="local veckit samples absent")
def test_real_veckit_samples_preflight_and_rescaled_score(capsys):
    data = VECKIT_DIR / "data"
    # T1 clean sample
    r_t1 = validate_h5ad(data / "sample_8.5.h5ad", "T1", data / "sample_9.5.h5ad")
    assert r_t1.ok

    # T2 raw-count sample_heart_9.25 vs log1p sample_heart_9.5 must trigger normalization WARN
    r_t2 = validate_h5ad(data / "sample_heart_9.25.h5ad", "T2", data / "sample_heart_9.5.h5ad")
    assert r_t2.ok
    assert any(c.name == "normalization_scale" and c.status == "WARN" for c in r_t2.checks)

    # End-to-end rescaled score of copy_last (sample_8.5) must read exactly 50.00 headline skill
    # and surface the inverted split-half ceiling warning on the tiny toy sample
    scored = run_rescaled_score(
        "T1",
        data / "sample_8.5.h5ad",
        data / "sample_9.5.h5ad",
        data / "sample_8.5.h5ad",
        seed=0,
        veckit_dir=VECKIT_DIR,
    )
    score_key = "official_skill_100"
    assert scored["skill"][score_key] == pytest.approx(50.0, abs=0.05)
    assert scored["skill"]["beats_floor"] is False
    assert len(scored["skill"]["warnings"]) == 1

    # CLI JSON smoke test
    rc = cli_main(["check", "--task", "T3", "--input", str(data / "sample_wt.h5ad"), "--reference", str(data / "sample_mab21l2_ko.h5ad"), "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True


def test_validator_handles_sparse_coords_and_duplicate_genes(tmp_path: Path):
    from scipy import sparse

    # Sparse nonnegative X should pass T1
    p_sparse = tmp_path / "sparse.h5ad"
    a = ad.AnnData(X=sparse.csr_matrix(np.eye(10, 4, dtype=np.float32)))
    a.var_names = ["G0", "G1", "G2", "G3"]
    a.write_h5ad(p_sparse)
    assert validate_h5ad(p_sparse, "T1").ok

    # 2-column spatial_3D should fail T2
    p_2col = _make_h5ad(
        tmp_path / "two_col.h5ad",
        np.ones((8, 4), dtype=np.float32),
        spatial_key="spatial_3D",
        coords=np.zeros((8, 2), dtype=np.float32),
    )
    assert not validate_h5ad(p_2col, "T2").ok

    # NaN in spatial_3D should fail T2
    coords_nan = np.zeros((8, 3), dtype=np.float32)
    coords_nan[0, 1] = np.nan
    p_nan_c = _make_h5ad(
        tmp_path / "nan_coords.h5ad",
        np.ones((8, 4), dtype=np.float32),
        spatial_key="spatial_3D",
        coords=coords_nan,
    )
    assert not validate_h5ad(p_nan_c, "T2").ok

    # Duplicate var_names should fail
    p_dup = _make_h5ad(
        tmp_path / "dup.h5ad",
        np.ones((8, 3), dtype=np.float32),
        genes=["G0", "G0", "G1"],
    )
    assert not validate_h5ad(p_dup, "T1").ok

    # weights_source is official for every task
    r_t1 = rescale_panel_to_skill("T1", {"de_score": 0.5}, {"de_score": 0.2}, {"de_score": 0.8})
    r_t2 = rescale_panel_to_skill("T2", {"de_score": 0.5}, {"de_score": 0.2}, {"de_score": 0.8})
    assert r_t1["weights_source"] == "official"
    assert r_t2["weights_source"] == "official"
    assert "headline_skill_100" not in r_t1
    assert r_t2["official_skill_100"] == 8.33


def test_t1_official_weights_ignore_energy_distance():
    floor = {"de_score": 0.0, "de_direction": 0.0, "mmd_u": 0.1, "variogram": 0.005}
    ceil = {"de_score": 0.6, "de_direction": 0.8, "mmd_u": 0.01, "variogram": 0.001}
    pred = {"de_score": 0.3, "de_direction": 0.4, "mmd_u": 0.055, "variogram": 0.003,
            "energy_distance": 1000.0}
    result = rescale_panel_to_skill("T1", pred, floor, ceil)
    expected = 66.67
    assert result["official_skill_100"] == pytest.approx(round(expected, 2))
    without_energy = {k: v for k, v in pred.items() if k != "energy_distance"}
    baseline = rescale_panel_to_skill("T1", without_energy, floor, ceil)
    assert result["official_skill_100"] == baseline["official_skill_100"]
    assert "energy_distance" in result["per_metric"]
    assert result["complete"] is True
    assert result["group_scores_100"]["cell_state_distribution"] == 66.67


def test_missing_group_scores_zero_without_renormalizing():
    floor = {"de_score": 0.0, "de_direction": 0.0, "mmd_u": 0.1, "variogram": 0.005}
    ceil = {"de_score": 0.6, "de_direction": 0.8, "mmd_u": 0.01, "variogram": 0.001}
    result = rescale_panel_to_skill("T1", {"de_score": 0.6}, floor, ceil)
    assert result["official_skill_100"] == 25.0
    assert result["group_scores_100"] == {
        "de_gene_recovery": 100.0,
        "change_direction": 0.0,
        "cell_state_distribution": 0.0,
        "gene_gene_covariation": 0.0,
    }
    assert result["complete"] is False
    assert result["beats_floor"] is False
    invalid = rescale_panel_to_skill("T1", {**floor, "de_score": float("nan")}, floor, ceil)
    assert invalid["complete"] is False
    assert invalid["group_scores_100"]["de_gene_recovery"] == 0.0


def test_severity_slope_is_two_sided():
    floor = {"severity_slope": -2.0}
    ceil = {"severity_slope": -0.5}
    pos = rescale_panel_to_skill("T3", {"severity_slope": 1.0}, floor, ceil)
    neg = rescale_panel_to_skill("T3", {"severity_slope": -1.0}, floor, ceil)
    assert pos["per_metric"]["severity_slope"]["skill_100"] == pytest.approx(75.0)
    assert neg["per_metric"]["severity_slope"]["skill_100"] == pytest.approx(75.0)
    assert pos["official_skill_100"] == neg["official_skill_100"]


def test_validator_rejects_non_float32(tmp_path: Path):
    rng = np.random.default_rng(3)
    p = _make_h5ad(tmp_path / "float64.h5ad", rng.random((10, 4)), dtype=np.float64)
    report = validate_h5ad(p, "T1")
    assert not report.ok
    assert any(c.name == "matrix_dtype" and c.status == "FAIL" for c in report.checks)


def test_validator_sparse_float32_does_not_densify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from scipy import sparse

    def fail_toarray(*args, **kwargs):
        raise AssertionError("sparse matrix must not be densified")

    monkeypatch.setattr(sparse.csr_matrix, "toarray", fail_toarray)
    p = tmp_path / "wide_sparse.h5ad"
    X = sparse.csr_matrix(([1.0, 2.0], ([0, 1], [0, 32767])), shape=(4, 32768), dtype=np.float32)
    ad.AnnData(X=X).write_h5ad(p)
    report = validate_h5ad(p, "T1")
    assert report.ok, report.to_dict()
    assert any(c.name == "matrix_dtype" and c.status == "PASS" for c in report.checks)

    p_precise = tmp_path / "wide_sparse_precise.h5ad"
    precise = sparse.csr_matrix(np.array([[1e8, 1e8], [1e8 + 8, 1e8 + 8]], dtype=np.float32))
    ad.AnnData(X=precise).write_h5ad(p_precise)
    precise_report = validate_h5ad(p_precise, "T1")
    variance_check = next(c for c in precise_report.checks if c.name == "population_variance")
    assert variance_check.status == "PASS"
    assert variance_check.detail["variable_genes"] == 2

    # Repeated non-uniform sparse rows must fail population_variance (exact column centering)
    p_const_sparse = tmp_path / "const_sparse.h5ad"
    row = np.array([1.5, 0.0, 2.25, 0.0], dtype=np.float32)
    const_csr = sparse.csr_matrix(np.tile(row, (12, 1)))
    ad.AnnData(X=const_csr).write_h5ad(p_const_sparse)
    const_rep = validate_h5ad(p_const_sparse, "T1")
    assert not const_rep.ok
    assert any(c.name == "population_variance" and c.status == "FAIL" for c in const_rep.checks)


def test_allow_reorder_marks_not_upload_ready_and_ceiling_overlap_rejected(tmp_path: Path):
    rng = np.random.default_rng(11)
    genes = ["G0", "G1", "G2", "G3"]
    ref = _make_h5ad(tmp_path / "ref.h5ad", rng.random((20, 4), dtype=np.float32), genes=genes)
    reord = _make_h5ad(tmp_path / "reord.h5ad", rng.random((20, 4), dtype=np.float32), genes=list(reversed(genes)))
    rep = validate_h5ad(reord, "T1", ref, allow_reorder=True)
    assert rep.ok
    assert rep.summary["upload_ready"] is False

    with pytest.raises(ValueError, match="ceiling_target_path"):
        run_rescaled_score("T1", reord, ref, ref, ceiling_target_path=ref)


def test_target_canary_and_community_controls_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import subprocess
    import sys

    rng = np.random.default_rng(19)
    genes = [f"G{i}" for i in range(12)]
    counts = rng.integers(0, 60, size=(24, 12)).astype(np.float32)
    counts[0, 0] = 63.0
    log1p_ref = np.log1p(counts)
    raw_from_expm1 = np.expm1(log1p_ref.astype(np.float64)).astype(np.float32)
    pred_log1p = np.log1p(rng.integers(0, 50, size=(24, 12)).astype(np.float32))

    ref_p = _make_h5ad(tmp_path / "ref.h5ad", log1p_ref, genes=genes)
    target_p = _make_h5ad(tmp_path / "target.h5ad", log1p_ref, genes=genes)
    raw_p = _make_h5ad(tmp_path / "raw_expm1.h5ad", raw_from_expm1, genes=genes)
    pred_p = _make_h5ad(tmp_path / "pred.h5ad", pred_log1p, genes=genes)
    perm_genes = genes[1:] + genes[:1]
    perm_p = _make_h5ad(tmp_path / "permuted.h5ad", pred_log1p, genes=perm_genes)

    # 1. Raw integer counts reconstructed via expm1 trigger WARN on normalization_scale
    rep_raw = validate_h5ad(raw_p, "T1", ref_p)
    assert any(c.name == "normalization_scale" and c.status == "WARN" for c in rep_raw.checks)

    # 2. Permuted gene order fails strictly and is marked upload_ready=False with --allow-reorder
    rep_perm_strict = validate_h5ad(perm_p, "T1", ref_p, allow_reorder=False)
    assert not rep_perm_strict.ok
    assert any(c.name == "gene_panel_alignment" and c.status == "FAIL" for c in rep_perm_strict.checks)

    rep_perm_reord = validate_h5ad(perm_p, "T1", ref_p, allow_reorder=True)
    assert rep_perm_reord.ok
    assert rep_perm_reord.summary["upload_ready"] is False
    assert any(c.name == "gene_panel_alignment" and c.status == "WARN" for c in rep_perm_reord.checks)

    # 3. CLI score rejects --input == --target and --ceiling-target == --target before invoking scorer
    def _forbid_scorer(*args, **kwargs):
        raise AssertionError("veckit scorer must not be invoked when input or ceiling equals target")

    monkeypatch.setattr("vec_preflight.cli._load_veckit_scorer", _forbid_scorer)
    bad_invocations = [
        ["score", "--task", "T1", "--input", str(target_p), "--target", str(target_p), "--reference", str(ref_p)],
        [
            "score",
            "--task",
            "T1",
            "--input",
            str(pred_p),
            "--target",
            str(target_p),
            "--reference",
            str(ref_p),
            "--ceiling-target",
            str(target_p),
        ],
    ]
    for argv in bad_invocations:
        # In-process check: fails closed (either non-zero return code or ValueError) before scorer load
        try:
            rc = cli_main(argv)
        except ValueError:
            pass
        else:
            assert rc != 0
        # Subprocess CLI exit code must be non-zero
        proc = subprocess.run(
            [sys.executable, "-m", "vec_preflight.cli", *argv],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"Expected non-zero exit for {argv}, got 0"


def test_library_size_ratio_invariant_to_cell_count_and_missing_anchor_incomplete(tmp_path: Path):
    rng = np.random.default_rng(99)
    pred = _make_h5ad(tmp_path / "pred_small.h5ad", rng.uniform(0.0, 2.0, size=(40, 20)).astype(np.float32))
    ref = _make_h5ad(tmp_path / "ref_large.h5ad", rng.uniform(0.0, 2.0, size=(200, 20)).astype(np.float32))
    report = validate_h5ad(pred, "T1", ref)
    assert not any(c.name == "library_size_vs_reference" and c.status == "WARN" for c in report.checks)

    floor = {"de_score": 0.1, "de_direction": 0.5, "mmd_u": 0.2, "variogram": 0.3}
    ceil = {"de_score": 0.9, "de_direction": 0.9, "mmd_u": float("nan"), "variogram": 0.1}
    pred_m = {"de_score": 0.5, "de_direction": 0.7, "mmd_u": 0.15, "variogram": 0.2}
    res = rescale_panel_to_skill("T1", pred_m, floor, ceil)
    assert res["complete"] is False
    assert res["score_mode"] == "local_diagnostic"
    assert res["per_metric"]["mmd_u"]["anchor_status"] == "missing"
    assert res["per_metric"]["mmd_u"]["skill_100"] is None
