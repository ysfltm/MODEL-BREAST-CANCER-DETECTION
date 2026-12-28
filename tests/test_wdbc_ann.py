"""Unit tests for the parts of the study where a silent mistake would invalidate the results."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

import wdbc_ann as wa

QUICK = wa.AnnConfig(hidden=(4,), optimizer="adamw", lr=0.01, max_epochs=5)


@pytest.fixture(scope="module")
def data():
    X, y, patient_id = wa.load_wdbc(wa.locate_dataset())
    return X, y, patient_id


def test_dataset_matches_its_description(data):
    X, y, patient_id = data
    assert X.shape == (569, 30)
    assert (int((y == 0).sum()), int((y == 1).sum())) == (357, 212)
    assert not X.isna().any().any()
    assert "id" not in X.columns and patient_id.is_unique


def test_l18_is_orthogonal_and_matches_the_factors():
    assert wa.L18.shape == (18, len(wa.FACTORS))
    assert wa.is_orthogonal(wa.L18)
    assert wa.L9.shape == (9, 4) and wa.is_orthogonal(wa.L9)
    assert [len(np.unique(c)) for c in wa.L18.T] == [len(v) for v in wa.FACTORS.values()]


def test_article_table_1_is_not_orthogonal():
    one_neuron_count_per_run = np.vstack([np.eye(20, dtype=int), np.eye(20, dtype=int)[18]])
    assert one_neuron_count_per_run.shape == (21, 20)
    assert not wa.is_orthogonal(one_neuron_count_per_run)


def test_signal_to_noise_ratios():
    assert wa.sn_smaller_is_better(np.array([0.1, 0.1])) == pytest.approx(20)
    assert wa.sn_larger_is_better(np.array([10.0, 10.0])) == pytest.approx(20)
    steady, erratic = np.array([0.1, 0.1]), np.array([0.05, 0.15])
    assert wa.sn_smaller_is_better(steady) > wa.sn_smaller_is_better(erratic)


def test_main_effects_and_anova_recover_a_known_factor():
    design = wa.design_table(wa.L18, wa.FACTORS)
    noise = np.random.default_rng(0).normal(0, 0.01, len(design))
    response = design["neurons"].map({8: 1.0, 15: 3.0, 30: 2.0}) + noise
    settings = wa.best_levels(wa.main_effects(design, response))
    anova = wa.taguchi_anova(design, response)
    assert settings["neurons"] == 15
    assert anova.loc["neurons", "contribution"] > 0.99
    assert anova["df"].drop("error (pooled)").sum() == 15
    assert wa.predict_sn(design, response, settings, anova) == pytest.approx(3.0, abs=0.02)


def test_anova_of_a_saturated_array_keeps_an_error_term():
    levels = {
        "neurons": [1, 2, 3],
        "lr": [1, 2, 3],
        "dropout": [1, 2, 3],
        "weight_decay": [1, 2, 3],
    }
    response = pd.Series(np.random.default_rng(1).normal(size=9), index=range(1, 10))
    anova = wa.taguchi_anova(wa.design_table(wa.L9, levels), response, pool_below=0.0)
    assert anova.loc["error (pooled)", "df"] == 2
    assert anova["pooled"].sum() == 1


def test_training_is_reproducible_and_networks_do_not_interact(data):
    X, y = data[0].to_numpy(), data[1].to_numpy()
    cfg = replace(QUICK, dropout=0.2)
    pair = wa.fit_ensemble(X, y, cfg, range(2)).member_proba(X)
    np.testing.assert_array_equal(pair, wa.fit_ensemble(X, y, cfg, range(2)).member_proba(X))
    alone = wa.fit_ensemble(X, y, cfg, range(1, 2)).member_proba(X)
    np.testing.assert_allclose(pair[1], alone[0], rtol=1e-9)
    assert not np.allclose(pair[0], pair[1])


def test_stacked_training_matches_a_plain_pytorch_loop(data):
    """One stacked network must learn exactly what nn.Linear + BCEWithLogitsLoss learns."""
    X, y = data[0].to_numpy(), data[1].to_numpy()
    cfg = wa.AnnConfig(hidden=(6, 3), activation="tanh", scaler="standard", optimizer="adamw")
    cfg = replace(cfg, lr=0.01, weight_decay=0.1, max_epochs=3)
    generator = torch.Generator().manual_seed(7)
    start = wa.StackedMLP(30, cfg, [generator])
    plain = nn.Sequential(nn.Linear(30, 6), nn.Tanh(), nn.Linear(6, 3), nn.Tanh(), nn.Linear(3, 1))
    plain = plain.double()
    with torch.no_grad():
        for layer, weight in zip(plain[::2], start.weights, strict=True):
            layer.weight.copy_(weight[0].T)
            layer.bias.zero_()
    n_stop = round(wa.STOP_FRACTION * len(y))
    fit, _ = train_test_split(np.arange(len(y)), test_size=n_stop, stratify=y, random_state=7)
    scaler = StandardScaler().fit(X[fit])
    inputs, targets = torch.as_tensor(scaler.transform(X[fit])), torch.as_tensor(y[fit]).double()
    optimizer = torch.optim.AdamW(plain.parameters(), lr=0.01, weight_decay=0.1)
    for _ in range(3):
        for batch in torch.randperm(len(fit), generator=generator).split(cfg.batch_size):
            optimizer.zero_grad()
            nn.BCEWithLogitsLoss()(plain(inputs[batch]).squeeze(1), targets[batch]).backward()
            optimizer.step()
    models = wa.fit_ensemble(X, y, cfg, range(7, 8))
    assert models.best_epochs == [3]
    with torch.no_grad():
        expected = torch.sigmoid(plain(torch.as_tensor(scaler.transform(X)))).squeeze(1).numpy()
    np.testing.assert_allclose(models.predict_proba(X), expected, rtol=1e-8)


def test_early_stopping_restores_the_best_epoch(data):
    X, y = data[0].to_numpy(), data[1].to_numpy()
    cfg = replace(QUICK, hidden=(30,), lr=0.05, max_epochs=200, patience=5)
    models = wa.fit_ensemble(X, y, cfg, range(3))
    for history, best_epoch in zip(models.histories, models.best_epochs, strict=True):
        assert history["stop_loss"].idxmin() + 1 == best_epoch
        assert len(history) == best_epoch + cfg.patience


def test_scaler_is_fitted_on_gradient_update_rows_only(data):
    X, y = data[0].to_numpy(), data[1].to_numpy()
    cfg = replace(QUICK, scaler="standard", max_epochs=1)
    n_stop = round(wa.STOP_FRACTION * len(X))
    assert wa.fit_ensemble(X, y, cfg, range(1)).scalers[0].n_samples_seen_ == len(X) - n_stop


def test_integer_and_float32_features_train_like_float64(data):
    X, y = np.round(data[0].to_numpy() * 1000), data[1].to_numpy()
    cfg = replace(QUICK, scaler="standard")
    expected = wa.fit_ensemble(X, y, cfg, range(1)).predict_proba(X)
    for dtype in (np.int64, np.float32):
        converted = X.astype(dtype)
        np.testing.assert_array_equal(converted, X)
        model = wa.fit_ensemble(converted, y, cfg, range(1))
        np.testing.assert_array_equal(model.predict_proba(converted), expected)


def test_prediction_rejects_missing_values(data):
    X, y = data[0].to_numpy().copy(), data[1].to_numpy()
    model = wa.fit_ensemble(X, y, QUICK, range(1))
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        model.predict_proba(X[:1])


def test_folds_are_disjoint_and_cover_everyone_once_per_repeat(data):
    y = data[1].to_numpy()
    splits = wa.make_splits(y, 5, [1, 2])
    assert len(splits) == 10
    for repeat in (0, 1):
        tests = [s["test"] for s in splits if s["repeat"] == repeat]
        assert sorted(np.concatenate(tests)) == list(range(len(y)))
    assert all(not set(s["train"]) & set(s["test"]) for s in splits)


def test_metrics_treat_malignant_as_positive():
    y = np.array([1, 1, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.1, 0.2, 0.7])
    metrics = wa.classification_metrics(y, p)
    assert (metrics["tp"], metrics["fn"], metrics["fp"], metrics["tn"]) == (2, 1, 1, 1)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["specificity"] == pytest.approx(1 / 2)


def test_higher_miss_cost_never_raises_the_threshold():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.clip(0.5 + 0.25 * (2 * y - 1) + rng.normal(0, 0.2, 400), 0, 1)
    thresholds = [wa.choose_threshold(y, p, cost) for cost in (1, 5, 20)]
    assert thresholds == sorted(thresholds, reverse=True)


def test_ensemble_averages_seeds_and_pools_folds():
    y = np.array([0, 1, 0, 1])
    folds = [
        (0, 0, [0, 1], [0.1, 0.4]),
        (0, 1, [0, 1], [0.3, 0.8]),
        (1, 0, [2, 3], [0.2, 0.9]),
    ]
    runs = pd.DataFrame(
        [
            {
                "config": "a",
                "repeat": 0,
                "fold": fold,
                "seed": seed,
                "test_index": np.array(index),
                "proba": np.array(p),
            }
            for fold, seed, index, p in folds
        ]
    )
    scores = wa.ensemble_scores(runs, y)
    labels, p = wa.pool_folds(scores, y)
    np.testing.assert_array_equal(labels, y)
    np.testing.assert_allclose(p, [0.2, 0.6, 0.2, 0.9])


def test_mcnemar_counts_discordant_pairs():
    a, b = np.array([1, 1, 1, 0, 1], bool), np.array([1, 0, 0, 1, 0], bool)
    only_a, only_b, p_value = wa.mcnemar_test(a, b)
    assert (only_a, only_b) == (3, 1)
    assert p_value == pytest.approx(0.625)


def test_refined_levels_are_valid_for_every_possible_optimum():
    for dropout in wa.FACTORS["dropout"]:
        levels = wa.refined_factors(
            {"neurons": 8, "lr": 0.01, "dropout": dropout, "weight_decay": 0.1}
        )
        assert all(len(set(values)) == 3 for values in levels.values())
        assert min(levels["dropout"]) >= 0 and max(levels["dropout"]) < 1


def test_corrected_t_test_is_more_cautious_than_the_plain_one():
    a = pd.Series([0.97, 0.98, 0.96, 0.99, 0.98])
    b = pd.Series([0.96, 0.96, 0.96, 0.97, 0.97])
    difference, p_value = wa.corrected_t_test(a, b, n_folds=5)
    assert difference == pytest.approx(0.012)
    assert p_value > stats.ttest_rel(a, b).pvalue
    assert wa.corrected_t_test(a, a, n_folds=5) == (0.0, 1.0)


def test_saved_model_gives_identical_predictions(data, tmp_path):
    X, y = data[0].to_numpy(), data[1].to_numpy()
    models = wa.fit_ensemble(X, y, QUICK, range(2))
    wa.save_model(models, 0.3, tmp_path / "model.pt")
    loaded, threshold = wa.load_model(tmp_path / "model.pt")
    assert threshold == 0.3
    np.testing.assert_array_equal(models.predict_proba(X), loaded.predict_proba(X))


def test_loss_concentration_finds_the_hard_patient():
    y = np.array([1, 0, 0, 0])
    runs = pd.DataFrame(
        {
            "config": ["a"],
            "log_loss": [1.0],
            "test_index": [np.arange(4)],
            "proba": [np.array([0.001, 0.01, 0.01, 0.01])],
        }
    )
    table = wa.loss_concentration(runs, y, top=1)
    assert table.loc["a", "loss_share_of_1_patients"] > 0.99
    assert table.loc["a", "malignant_among_them"] == 1


def test_wilson_interval_contains_the_estimate_and_handles_empty_samples():
    low, high = wa.wilson_interval(112, 114)
    assert (round(low, 3), round(high, 3)) == (0.938, 0.995)
    assert np.isnan(wa.wilson_interval(0, 0)).all()
