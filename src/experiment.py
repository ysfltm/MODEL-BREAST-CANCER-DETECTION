# %% [markdown]
# # Breast cancer classification with an ANN tuned by the Taguchi method

# %% [markdown]
# ## 1. Code
#
# ### 1.1 Dependencies and seed

# %% [include] setup

# %% [script-only]
import matplotlib

matplotlib.use("Agg")

from wdbc_ann import *

warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive")

display = print

# %% [markdown]
# ### 1.2 Data loading and audit

# %% [include] data

# %% [markdown]
# ### 1.3 Model and training
#
# The protocol trains more than two thousand small networks. Training them one by one is slow, so
# `StackedMLP` holds K independent networks in tensors of shape `(K, inputs, outputs)` and trains
# them in one pass. The networks never exchange information. A unit test checks that a stacked
# network learns the same weights as an ordinary `nn.Linear` network.

# %% [include] model

# %% [markdown]
# ### 1.4 Evaluation tools

# %% [include] evaluation

# %% [markdown]
# ### 1.5 Taguchi method
#
# * The **orthogonal array** lists which combinations to run. In an L18 every pair of factors shows
#   all its level combinations equally often, so 18 runs replace a full factorial of
#   2 x 3^7 = 4,374.
# * The **signal-to-noise ratio (S/N)** scores each run over deliberately varied *noise*
#   (different data folds and initial weights). It rewards a good average **and** a small spread.

# %% [include] taguchi

# %% [markdown]
# ### 1.6 Classical baselines and nested cross-validation

# %% [include] baselines

# %% [markdown]
# ### 1.7 Plots and saving

# %% [include] plots

# %% [include] persistence

# %%
import time
from dataclasses import replace

RESULTS = Path("results")
FIGURES = RESULTS / "figures"
NOISE_SEEDS = range(3)  # weight-initialisation seeds of the Taguchi outer array
ENSEMBLE_SEEDS = range(100, 110)  # members of the ensembles; never used for tuning
CONFIRMATION_SPLIT_SEEDS = [101, 102, 103]  # fresh folds, never used for tuning
FN_COST = 10  # assumption: one missed cancer is as costly as ten false alarms
RUN_NESTED_CV = True  # the slowest part; set to False for a quick run

started = time.perf_counter()
report: dict = {}

# %% [markdown]
# ## 2. Dataset inspection
#
# WDBC contains 569 patients. Ten properties of the cell nuclei were measured on digitised
# fine-needle-aspirate images; each is summarised by its mean, standard error and "worst" value
# (mean of the three largest), which gives 30 features.

# %%
X_frame, y_series, patient_id = load_wdbc(locate_dataset())
X, y = X_frame.to_numpy(), y_series.to_numpy()
audit = audit_dataset(X_frame, y_series, patient_id)
report["audit"] = audit.to_dict()
display(audit.to_frame())
save_figure(plot_data_overview(X_frame, y_series), "01_data_overview", FIGURES)

# %% [markdown]
# ## 3. Protocol: lock the test set
#
# 114 patients (20%, stratified) are set aside now and used **once**, in part 9. Every choice below
# uses the other 455. (The descriptive audit in part 2 did cover all 569 patients, before this split.)
# The article used 70/15/15; cross-validation on 80% uses the scarce data
# better than one fixed validation set.

# %%
dev_rows, test_rows = train_test_split(
    np.arange(len(y)), test_size=0.20, stratify=y, random_state=SEED
)
X_dev, y_dev = X[dev_rows], y[dev_rows]
tuning_splits = make_splits(y_dev, 5, [SEED])
confirmation_splits = make_splits(y_dev, 5, CONFIRMATION_SPLIT_SEEDS)
print(f"development: {len(y_dev)} patients, {y_dev.mean():.1%} malignant")
print(f"test:        {len(test_rows)} patients, {y[test_rows].mean():.1%} malignant")

# %% [markdown]
# ## 4. Iteration 0: an ANN in the style of the article
#
# One hidden layer, 15 sigmoid neurons, gradient descent, cross-entropy, early stopping, inputs
# scaled to [-1, 1]. Each configuration is trained 15 times (5 folds x 3 seeds). The same network
# is also trained on unscaled inputs to check the scaling decision.
#
# One output neuron with a sigmoid is used instead of the article's two softmax neurons. For two
# classes they are mathematically equivalent, with fewer redundant weights.

# %%
baseline_configs = {
    "article-style, scaled": ARTICLE_CONFIG,
    "article-style, unscaled": replace(ARTICLE_CONFIG, scaler="none"),
}
baseline = summarise_runs(
    cross_validate_ann(X_dev, y_dev, baseline_configs, tuning_splits, NOISE_SEEDS)
)
report["iteration_0"] = baseline.to_dict("index")
display(baseline.round(4))

# %% [markdown]
# ## 5. Iteration 1: does the number of neurons matter?
#
# The article varies the hidden layer from 10 to 20 neurons and reports a clear peak at 15. Here
# the same sweep is repeated with 15 replicates per size, plus two very small networks.

# %%
sweep_configs = {n: replace(ARTICLE_CONFIG, hidden=(n,)) for n in (2, 5, *range(10, 21))}
sweep_runs = cross_validate_ann(X_dev, y_dev, sweep_configs, tuning_splits, NOISE_SEEDS)
sweep = summarise_runs(sweep_runs)
report["iteration_1"] = sweep.to_dict("index")
display(sweep.round(4))
save_figure(plot_neuron_sweep(sweep), "02_neuron_sweep", FIGURES)

article_range = sweep.loc[10:20, "accuracy_mean"]
print(f"spread between 10 and 20 neurons: {100 * np.ptp(article_range):.2f} points")
print(f"typical replicate std:            {100 * sweep['accuracy_std'].mean():.2f} points")

# %% [markdown]
# If the differences between sizes are smaller than the replicate standard deviation, no size can
# be called optimal. Tuning the neuron count alone is then not enough, so the next step varies
# eight factors together.
#
# ## 6. Iteration 2: Taguchi L18 screening

# %%
study = run_taguchi(X_dev, y_dev, tuning_splits, NOISE_SEEDS)
report["iteration_2"] = {
    "runs": study["design"].join(study["summary"]).to_dict("index"),
    "effects": study["effects"].to_dict("records"),
    "anova": study["anova"].to_dict("index"),
    "settings": study["settings"],
    "predicted_sn": study["predicted_sn"],
}
display(study["design"].join(study["summary"].round(4)))
display(study["anova"].astype(float).round(3))
save_figure(plot_main_effects(study["effects"], study["anova"]), "03_main_effects", FIGURES)
accuracy_settings = best_levels(main_effects(study["design"], study["summary"]["sn_accuracy"]))
report["iteration_2"]["settings_by_accuracy"] = accuracy_settings
print("selected levels:          ", study["settings"])
print("selected by accuracy S/N: ", accuracy_settings)

# %% [markdown]
# ## 7. Iteration 3: refinement and confirmation

# %%
refinement = run_taguchi(
    X_dev,
    y_dev,
    tuning_splits,
    NOISE_SEEDS,
    array=L9,
    factors=refined_factors(study["settings"]),
    fixed=study["settings"],
)
display(refinement["design"].join(refinement["summary"].round(4)))
print("refined levels:", refinement["settings"])

# %%
candidates = {
    "Article-style ANN": ARTICLE_CONFIG,
    "Taguchi L18": study["config"],
    "Taguchi L18 + L9": refinement["config"],
}
confirmation_runs = cross_validate_ann(
    X_dev, y_dev, candidates, confirmation_splits, ENSEMBLE_SEEDS
)
confirmation = summarise_runs(confirmation_runs)
display(confirmation.round(4))

refined, screened = confirmation.loc["Taguchi L18 + L9"], confirmation.loc["Taguchi L18"]
accept_refinement = bool(
    refined["sn_log_loss"] > screened["sn_log_loss"]
    and refined["accuracy_mean"] >= screened["accuracy_mean"]
)
final_name = "Taguchi L18 + L9" if accept_refinement else "Taguchi L18"
final_config = candidates[final_name]
print("refinement accepted:", accept_refinement)
print("final configuration:", final_config)

# Gains over the article-style ANN are compared because fresh folds shift every S/N level.
article_sn = confirmation.loc["Article-style ANN", "sn_log_loss"]
sn_gains = {
    "L18 predicted": study["predicted_sn"] - sweep.loc[15, "sn_log_loss"],
    "L18 confirmed": screened["sn_log_loss"] - article_sn,
    "L18 + L9 confirmed": refined["sn_log_loss"] - article_sn,
}
for name, gain in sn_gains.items():
    print(f"S/N gain over the article-style ANN, {name}: {gain:+.2f} dB")

# %% [markdown]
# **Why can accuracy improve while S/N does not?** The S/N squares the log-loss, so a few patients
# predicted confidently wrong can dominate it. The next table measures this.

# %%
concentration = loss_concentration(confirmation_runs, y_dev)
display(concentration.round(4))

# %% [markdown]
# **Ensembling.** Averaging the ten networks that differ only in their seed removes most of the
# variation caused by initial weights and by the early-stopping split. The table compares single
# networks with ensembles on the same folds, using a t-test corrected for overlapping training sets.

# %%
ensembles = ensemble_scores(confirmation_runs, y_dev)
metrics = ["accuracy", "recall", "log_loss", "roc_auc"]
ensemble_table = ensembles.groupby("config", sort=False)[metrics].mean()
ensemble_table["accuracy_std"] = ensembles.groupby("config")["accuracy"].std()
display(ensemble_table.round(4))

by_config = {name: group.reset_index() for name, group in ensembles.groupby("config")}
comparison = {}
for metric in ("accuracy", "log_loss"):
    difference, p_value = corrected_t_test(
        by_config[final_name][metric], by_config["Article-style ANN"][metric], n_folds=5
    )
    comparison[metric] = {"difference": difference, "p_value": p_value}
    print(f"{final_name} minus article-style, {metric}: {difference:+.4f} (p = {p_value:.3f})")

report["iteration_3"] = {
    "refinement_runs": refinement["design"].join(refinement["summary"]).to_dict("index"),
    "refined_settings": refinement["settings"],
    "refinement_accepted": accept_refinement,
    "confirmation": confirmation.to_dict("index"),
    "ensembles": ensemble_table.to_dict("index"),
    "sn_gains": sn_gains,
    "loss_concentration": concentration.to_dict("index"),
    "final_minus_article": comparison,
    "final_config": asdict(final_config),
}

# %% [markdown]
# ## 8. Decision threshold and misclassification cost
#
# The two errors are not equal. A **false negative** sends a patient with cancer home. A **false
# positive** leads to a further biopsy and anxiety. With the assumption that one missed cancer
# costs as much as ten false alarms, the threshold is chosen on out-of-fold *development*
# predictions. The factor ten is an illustration, not a clinical standard, so other values are shown.

# %%
y_pool, p_pool = pool_folds(by_config[final_name], y_dev)
cost_rows = []
for fn_cost in (1, 5, 10, 20):
    threshold = choose_threshold(y_pool, p_pool, fn_cost)
    scores = classification_metrics(y_pool, p_pool, threshold)
    kept = {k: scores[k] for k in ("accuracy", "precision", "recall", "specificity")}
    cost_rows.append({"fn_cost": fn_cost, "threshold": threshold, **kept})
cost_table = pd.DataFrame(cost_rows).set_index("fn_cost")
cost_threshold = float(cost_table.loc[FN_COST, "threshold"])
report["thresholds"] = cost_table.to_dict("index")
display(cost_table.round(4))
save_figure(plot_cost_curve(y_pool, p_pool, FN_COST, cost_threshold), "04_cost_curve", FIGURES)

# %% [markdown]
# ## 9. Final evaluation on the test set
#
# The configuration, the ensemble size and both thresholds are now fixed. The final model is
# trained on all 455 development patients and the test set is opened once.

# %%
final_model = fit_ensemble(X_dev, y_dev, final_config, ENSEMBLE_SEEDS)
save_figure(plot_learning_curves(final_model), "05_learning_curves", FIGURES)

X_test, y_test = X[test_rows], y[test_rows]
p_test = final_model.predict_proba(X_test)
test_scores = {
    "Taguchi ANN (threshold 0.50)": (p_test, 0.5),
    f"Taguchi ANN (threshold {cost_threshold:.2f})": (p_test, cost_threshold),
}
others = predict_all_models(
    X_dev, y_dev, X_test, {"Article-style ANN": ARTICLE_CONFIG}, ENSEMBLE_SEEDS
)
test_table = pd.DataFrame(
    {name: classification_metrics(y_test, *pair) for name, pair in (test_scores | others).items()}
).T
display(test_table.astype(float).round(4))

# %%
headline = test_table.iloc[0]
intervals = {
    "accuracy": wilson_interval(headline["tn"] + headline["tp"], len(y_test)),
    "recall": wilson_interval(headline["tp"], headline["tp"] + headline["fn"]),
    "precision": wilson_interval(headline["tp"], headline["tp"] + headline["fp"]),
    "roc_auc": bootstrap_auc_interval(y_test, p_test),
}
for name, (low, high) in intervals.items():
    print(f"{name:10s} {headline[name]:.3f}   95% CI [{low:.3f}, {high:.3f}]")

save_figure(
    plot_confusion(y_test, p_test, {"Default": 0.5, "Cost-based": cost_threshold}),
    "06_confusion_matrix",
    FIGURES,
)
roc_scores = {
    "Taguchi ANN": p_test,
    "Article-style ANN": others["Article-style ANN"][0],
    "Logistic regression": others["Logistic regression"][0],
}
save_figure(plot_roc(y_test, roc_scores), "07_roc_curve", FIGURES)

# %% [markdown]
# **Which patients were misclassified?** Each error is shown with the predicted probability and
# three strong features expressed as z-scores of the development set (0 = average patient).

# %%
wrong = np.flatnonzero((p_test >= 0.5) != y_test)
z_scores = (X_frame - X_frame.iloc[dev_rows].mean()) / X_frame.iloc[dev_rows].std()
errors = z_scores.iloc[test_rows[wrong]][["area_worst", "concave_points_worst", "texture_mean"]]
errors.insert(0, "p_malignant", p_test[wrong])
errors.insert(0, "true_class", np.where(y_test[wrong] == 1, "malignant", "benign"))
display(errors.round(3))

report["test"] = {
    "metrics": test_table.to_dict("index"),
    "intervals_threshold_0.5": intervals,
    "cost_threshold": cost_threshold,
    "misclassified": errors.to_dict("index"),
}

# %% [markdown]
# ## 10. Nested cross-validation: is the ANN really better?
#
# With 114 test patients one error is worth 0.9 points, so a single split cannot rank good models.
# Here the Taguchi L18 study is repeated from scratch inside each of five outer folds, followed by
# the ten-network ensemble (the small L9 refinement is skipped to save time). Every one of the 569
# patients is predicted once by a model that never saw them.
#
# This estimates how well the *procedure* works. The development patients were used in the design
# above (for example to choose the factor levels), so a small optimism remains.

# %%
if RUN_NESTED_CV:
    nested, selections = nested_cross_validation(X, y, NOISE_SEEDS, ENSEMBLE_SEEDS)
    nested_table = summarise_nested(nested)
    display(nested_table.round(4))
    display(selections)

    nested["correct"] = (nested["score"] >= nested["threshold"]) == nested["y"]
    correct = nested.pivot(index="row", columns="model", values="correct")
    mcnemar_rows = {}
    for rival in correct.columns.drop("Taguchi ANN"):
        only_ann, only_rival, p_value = mcnemar_test(
            correct["Taguchi ANN"].to_numpy(), correct[rival].to_numpy()
        )
        mcnemar_rows[rival] = {
            "only ANN correct": only_ann,
            "only rival correct": only_rival,
            "p_value": p_value,
        }
    mcnemar_table = pd.DataFrame(mcnemar_rows).T
    display(mcnemar_table.round(4))

    ann_errors = ~correct["Taguchi ANN"]
    all_wrong = int((~correct).all(axis=1).sum())
    print(f"Taguchi ANN errors: {ann_errors.sum()} of {len(correct)}")
    print(f"patients misclassified by every model: {all_wrong}")
    report["nested_cv"] = {
        "metrics": nested_table.to_dict("index"),
        "pooled_accuracy": correct.mean().to_dict(),
        "pooled_accuracy_ci": {m: wilson_interval(c.sum(), len(c)) for m, c in correct.items()},
        "mcnemar_vs_taguchi_ann": mcnemar_table.to_dict("index"),
        "selected_levels": selections.to_dict("index"),
        "wrong_for_every_model": all_wrong,
    }

# %% [markdown]
# ## 11. Save and reuse the model

# %%
save_model(final_model, cost_threshold, RESULTS / "final_model.pt")
report["runtime_minutes"] = round((time.perf_counter() - started) / 60, 1)
report["versions"] = {"torch": torch.__version__, "numpy": np.__version__}
save_json(report, RESULTS / "metrics.json")

reloaded, stored_threshold = load_model(RESULTS / "final_model.pt")
example = X_test[:1]
print(f"P(malignant) = {reloaded.predict_proba(example)[0]:.3f}, true class = {y_test[0]}")
print(f"runtime: {report['runtime_minutes']} minutes")
