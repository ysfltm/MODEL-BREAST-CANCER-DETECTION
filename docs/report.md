# Breast cancer classification with an artificial neural network tuned by the Taguchi method

**Project report** · Authors: Yassine Raddadi, Youssef Litaiem, Dhia Raddaoui, Anas Nafti, Nada Ben Rhouma, Mohamed Jemili · Course: Advanced Machine Learning · Date: 28 December 2026

## Abstract

We classify 569 breast masses from the Wisconsin Diagnostic Breast Cancer (WDBC) dataset as benign or malignant with an artificial neural network (ANN). Our reference is Rahman et al. (2021), who use the Taguchi method to choose 15 hidden neurons and report 98.8% accuracy. We extend their idea to eight design factors with a true L18 orthogonal array and signal-to-noise ratios, and evaluate under a stricter protocol.

The final model, an ensemble of ten small networks, reaches **98.2% accuracy, 95.2% recall, 100% precision and 0.997 ROC-AUC** on 114 held-out patients (95% confidence interval for accuracy: 93.8 to 99.5%). In nested cross-validation over all 569 patients, the tuned ANN makes 12 errors (97.9%), against 18 for an ANN in the style of the article, 13 for an SVM and 15 for logistic regression. The gain over the article-style network is encouraging but not statistically proven (p = 0.07), and the ANN is not better than the SVM.

## 1. Introduction

**Problem.** Given 30 measurements of cell nuclei from a fine-needle aspirate of a breast mass, predict whether the mass is malignant.

**Context.** Fine-needle aspiration is quick and minimally invasive, but reading the sample depends on the experience of the examiner. Computer-aided diagnosis can offer a consistent second opinion.

**Motivation.** The two possible errors are not equal. A missed cancer (false negative) delays treatment. A false alarm (false positive) leads to a further biopsy and anxiety. A useful model must therefore be accurate, stable from one training run to the next, and explicit about this trade-off.

**Objectives**

1. Build an ANN classifier that maximises accuracy on unseen patients.
2. Use the Taguchi method to find settings that work well *and* consistently.
3. Measure performance without data leakage and with its uncertainty.
4. Compare the result with the reference article and with simpler models.

## 2. Literature review

### 2.1 Reference article

Rahman et al. (2021) address one question: how many neurons should the hidden layer have? Too few underfit, too many overfit. They train a network with one sigmoid hidden layer and a softmax output in MATLAB, vary the hidden layer from 10 to 20 neurons on four data partitions, and select 15 neurons with a 70/15/15 split.

**Contributions**

- It treats the choice of network size as a designed experiment rather than trial and error.
- It reports 98.8% average test accuracy over 30 runs, and 98.7% in 10-fold cross-validation.
- It compares the network with 20 classical classifiers and with seven published results.

**Critical reading.** Reading the article closely changed how we designed our own study.

| Observation in the article | Why it matters | What we do |
|---|---|---|
| Table 1, called L21(2²⁰), activates a single neuron count per run, and run 21 repeats run 19. | Its columns are not balanced against each other, so it is not an orthogonal array. It is a one-factor sweep. | Use a standard L18 and verify its orthogonality in a unit test. |
| No signal-to-noise ratio is reported. | S/N is what makes the Taguchi method about *robustness*. | Compute S/N over data folds and weight initialisations. |
| Fifteen neurons lead the next best size by 0 to 0.5 points, depending on the partition. No spread is given. | One patient in an 85-patient validation set is worth 1.2 points. | Repeat every setting 15 times and report the standard deviation. |
| The test matrix (Figure 10) contains 170 patients with 2 errors. | The 95% interval is about 95.8 to 99.7%. The 0.56-point lead over the next best method corresponds to one patient. | Report intervals and paired tests. |
| "Sensitivity 99.1%" uses *normal* as the positive class. | Recall for *cancer* is the lower figure, 62/63 = 98.4%. | Malignant is always the positive class. |
| The network has 31 inputs, but the dataset has 30 features. | The patient ID may have been included. The article does not say. | Remove the ID when loading the data. |

These points do not make the article's result wrong. They mean that its precision is lower than two decimals suggest.

### 2.2 Related work

The accuracies below are those quoted by Rahman et al. (2021). They come from different splits and protocols, so differences below about two points should not be read as a ranking.

| Study | Method | Accuracy |
|---|---|---|
| Xue et al. (2014) | Particle swarm feature selection + KNN | 92.98% |
| Aalaei et al. (2016) | Genetic algorithm + ANN | 96.50% |
| Zheng et al. (2014) | K-means + SVM | 97.38% |
| Salama and Abdelhalim (2012) | Sequential minimal optimisation (SVM) | 97.70% |
| Abdar et al. (2020) | Nested ensemble | 98.07% |
| Quy et al. (2020) | ANN trained by adaptive particle swarm | 98.24% |
| Rahman et al. (2021) | ANN, 15 neurons | 98.80% |

The dataset's authors already obtained an estimated 97.5% with one separating plane on three features (Mangasarian et al., 1995; `wdbc.names`). Agarap (2018) also found several standard algorithms above 90% on this dataset. A strong simple baseline is therefore essential.

The Taguchi method has been applied to neural networks since the 1990s (Khaw et al., 1995; Peterson et al., 1995; Packianather et al., 2000; Kim and Yum, 2004). It has a known limitation: Box (1988) showed that S/N ratios can mix changes in the mean with changes in the spread. This is one reason why a confirmation experiment is needed.

## 3. Dataset description

WDBC (Wolberg, Street and Mangasarian, 1995) contains 569 patients: **357 benign (62.7%) and 212 malignant (37.3%)**. Ten properties of the nuclei (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension) are each summarised by mean, standard error and "worst" value (mean of the three largest). This gives 30 numeric features. Our file is byte-identical to the UCI original.

![Feature scales and class separation](../results/figures/01_data_overview.png)

*Figure 1. Left: the median of each feature, on a log scale. Right: three features by class.*

**Does the data need preparation?**

| Question | Finding | Decision and reason |
|---|---|---|
| Missing values | None. 13 patients have zero concavity; all are benign. | No imputation. The zeros are real measurements: no concave part. |
| Duplicates | None, in rows or IDs. | Nothing to remove. No patient can be on both sides of a split. |
| ID column | Not a biological measurement. | Removed. A network could memorise it. |
| Scale | The largest feature maximum is 142,560 times the smallest. | **Scaling is required.** Tested: without it, accuracy is 62.6%. |
| Outliers | 53.8% of malignant patients have at least one IQR outlier, against 16.0% of benign ones. | Kept. Extreme nuclei are what cancer looks like. Robust and power scaling are tested instead of deletion. |
| Class balance | 63/37, a mild imbalance. | Stratified splits. No SMOTE: it would invent patients. Unequal costs are handled by the threshold. |
| Collinearity | 21 of 435 feature pairs have \|r\| > 0.9. | All features kept. Redundancy harms the interpretation of coefficients, not regularised prediction. |
| Splitting | Only 569 patients. | 80% development (455) and 20% test (114), stratified. Cross-validation inside the development set. |

**Alternatives considered for the split.** The article's 70/15/15 leaves 85 validation patients, where one error is worth 1.2 points. Five-fold cross-validation uses all 455 development patients for validation, at the cost of more training.

## 4. Methodology

### 4.1 Overview

1. Lock 114 test patients away.
2. Iteration 0: train an ANN in the style of the article.
3. Iteration 1: vary only the number of neurons, as the article does.
4. Iteration 2: Taguchi L18 over eight factors.
5. Iteration 3: L9 refinement, then confirmation on fresh folds and seeds.
6. Choose the decision threshold on development data.
7. Evaluate once on the test set.
8. Nested cross-validation on all patients, with classical baselines.

### 4.2 Network architecture

The final network has 30 inputs, **one hidden layer of 30 ReLU neurons**, dropout of 0.5 and one sigmoid output: 961 parameters. The prediction is the mean probability of ten such networks.

| Choice | Alternatives considered | Reason |
|---|---|---|
| One hidden layer | Two layers | The L18 favoured one layer (+1.1 dB). The classes are almost linearly separable, so depth adds variance, not useful capacity. |
| 30 neurons | 8, 15, 45, 60 | Selected by the L18 and kept by the L9. With dropout and weight decay, extra neurons do not cause overfitting here. |
| ReLU | Sigmoid, tanh | Best level in the L18, but a weak effect (7% of the variance). Tanh was selected in all outer folds, so the two are interchangeable here. |
| One sigmoid output | Two softmax outputs (article) | Mathematically equivalent for two classes, with fewer redundant weights. |
| Binary cross-entropy | Squared error, focal loss | It is the likelihood of a yes/no outcome and gives usable probabilities. Focal loss targets much stronger imbalance. |
| AdamW | SGD with momentum | Adapts the step size per weight and separates weight decay from the gradient (Loshchilov and Hutter, 2019). SGD is kept for the article-style baseline. |
| Dropout + weight decay + early stopping | Any one alone | About 390 training patients for 961 weights call for regularisation. Early stopping also sets the training length. |
| Ensemble of ten | One network | Removes most of the randomness due to initial weights and to the early-stopping split (Lakshminarayanan et al., 2017). It costs ten times the training, which here is seconds. |

### 4.3 The Taguchi method

A Taguchi study separates **control factors**, which we choose, from **noise factors**, which we cannot control in practice. The aim is a setting that performs well *despite* the noise.

**Orthogonal array.** Eight factors with two or three levels give 2 × 3⁷ = 4,374 combinations. An L18 array tests 18 of them, chosen so that every pair of factors shows all its level combinations equally often. The average effect of each factor can then be estimated separately.

| Control factor | Level 1 | Level 2 | Level 3 |
|---|---|---|---|
| Hidden layers | 1 | 2 | |
| Neurons (first layer) | 8 | 15 | 30 |
| Activation | sigmoid | tanh | ReLU |
| Learning rate | 0.003 | 0.01 | 0.03 |
| Batch size | 16 | 32 | 64 |
| Dropout | 0 | 0.2 | 0.4 |
| Weight decay | 0.01 | 0.1 | 1.0 |
| Scaling | standard | robust | power |

**Noise factors.** Five data folds × three weight seeds give 15 replicates per run, or 270 trainings.

**Signal-to-noise ratio.** For a response *y* that should be small:

> S/N = −10 · log₁₀( mean(y²) )

It increases when the average improves and when the spread shrinks. The response is the validation log-loss. Accuracy on 91 patients moves in steps of 1.1 points, which is too coarse to separate good networks.

**Why Taguchi rather than another search?** A full grid would need 65,610 trainings. Random or Bayesian search may find a slightly better point, but does not show *which* factors matter. Taguchi gives an interpretable ranking for 270 trainings and matches the reference article. Its price is the assumption that factors act additively, which we check with a confirmation run.

### 4.4 Protection against leakage

- The scaler is fitted only on the rows used for weight updates, inside each fold.
- Early stopping uses its own 15% of each training fold, never the fold that is scored.
- Confirmation uses folds and seeds that tuning never saw.
- The threshold is chosen on out-of-fold development predictions.
- As a sanity check, the final configuration was trained on shuffled development labels (`tools/check_shuffled_labels.py`). Over 50 shuffles the test AUC averaged 0.48 (standard deviation 0.18), which is chance level, against 0.997 with the true labels.
- One caveat: the descriptive audit (section 3, Figure 1) covered all 569 patients before the split. No model was fitted or compared on the test patients at that stage.

## 5. Implementation

**Tools.** Python 3.12, PyTorch 2.16 (CPU), scikit-learn 1.10, pandas, NumPy, SciPy, Matplotlib.

**Why PyTorch rather than Keras?** Both are available in Colab, and Keras code is shorter. The protocol, however, trains about 2,500 networks. In PyTorch, the replicates of one configuration can be stored in tensors of shape (K, inputs, outputs) and trained together. The complete study takes 11 to 13 minutes on a laptop CPU.

| File | Role |
|---|---|
| `src/wdbc_ann.py` | All functions: data, model, evaluation, Taguchi, baselines, plots |
| `src/experiment.py` | The experiment, step by step, with explanations |
| `breast_cancer_ann_taguchi.ipynb` | Self-contained Colab notebook, generated from the two files above |
| `tests/` | Unit tests |

**Code health.** The tests check, among other things, that the L18 is orthogonal, that the article's Table 1 is not, that stacked training gives the same weights as an ordinary PyTorch loop, that scalers never see early-stopping rows, that folds do not overlap, and that a saved model gives identical predictions. The code passes the `ruff` linter.

**Reproducibility.** Every random step has a fixed seed, and calculations use 64-bit numbers on one thread. Two complete runs on the same machine agreed to six decimals on all stored metrics. Another processor or library version can change individual trainings: in one re-run a single L18 run differed, which moved the predicted S/N gain from +2.80 to +2.66 dB, the p-value of the number of layers from 0.006 to 0.012 and the share of weight decay from 6.7% to 5.2%. The selected settings, the test-set error counts and the 12 nested cross-validation errors were unchanged.

## 6. Experimental protocol

| Stage | Data | Trainings | Selection criterion |
|---|---|---|---|
| Iteration 0: article-style ANN, scaled and unscaled | 455 dev., 5 folds × 3 seeds | 30 | none |
| Iteration 1: 13 network sizes | same | 195 | none |
| Iteration 2: Taguchi L18 | same | 270 | S/N of log-loss |
| Iteration 3a: Taguchi L9 refinement | same | 135 | S/N of log-loss |
| Iteration 3b: confirmation of 3 candidates | 455 dev., 15 new folds × 10 new seeds | 450 | rule below |
| Final test | 114 test | 20 | none, used once |
| Nested cross-validation | all 569, 5 outer folds | 1,450 | L18 inside each fold |

**Rule fixed before the confirmation run:** the refined network replaces the L18 optimum only if it has a better S/N and an accuracy at least as high.

**Fixed settings.** At most 200 epochs, early stopping after 20 epochs without improvement, He initialisation for ReLU and Glorot for the others.

**Pilot.** A pilot on development data led to two changes before the study: the learning-rate levels were raised, because 0.001 did not converge within the budget, and standardisation was added before the power transform, because the transform was numerically unstable on features near 0.01.

**Metrics.** Accuracy, precision, recall, F1-score, confusion matrix and ROC-AUC, with malignant as the positive class. Proportions have Wilson 95% intervals; the AUC has a bootstrap interval. Cross-validated differences use the corrected t-test of Nadeau and Bengio (2003), and nested predictions use McNemar's exact test.

## 7. Results and discussion

### 7.1 Iteration 0: article-style ANN

The article-style network reaches **96.6 ± 1.8%** validation accuracy. Without scaling, the same network predicts "benign" for every patient (62.6%). Scaling is the most important preprocessing step.

### 7.2 Iteration 1: is 15 the right number of neurons?

![Accuracy against number of neurons](../results/figures/02_neuron_sweep.png)

*Figure 2. Validation accuracy by hidden-layer size. Bars show one standard deviation over 15 replicates.*

Between 10 and 20 neurons, mean accuracy varies by 0.5 points while the replicate standard deviation is 1.6 points. Fifteen is nominally the best size in that range, but two neurons do equally well (96.6%). **We could not reproduce the clear peak shown in the article.** The number of neurons alone is not the lever to pull.

### 7.3 Iteration 2: Taguchi L18

![Main effects on S/N](../results/figures/03_main_effects.png)

*Figure 3. Mean S/N at each factor level. The percentage is the factor's share of the S/N variance.*

| Factor | Selected | Share of variance | p-value |
|---|---|---|---|
| Neurons | 30 | 34.7% | 0.004 |
| Scaling | standard | 20.7% | 0.016 |
| Hidden layers | 1 | 19.6% | 0.006 |
| Activation | ReLU | 6.8% | 0.16 |
| Weight decay | 0.1 | 6.7% | 0.16 |
| Dropout | 0.4 | 3.5% | pooled |
| Batch size | 16 | 1.9% | pooled |
| Learning rate | 0.01 | 1.3% | pooled |

Factors below 5% are pooled into the error term. The p-values are indicative only: pooling after seeing the data makes them optimistic, and an L18 mixes two-factor interactions into the main effects.

Two further observations keep this in proportion. All 18 runs have accuracies between 96.6 and 97.7%, so the response is flat. And using the S/N of *accuracy* instead of log-loss would select two layers, a learning rate of 0.03 and a weight decay of 1.0: the choice of response matters.

### 7.4 Iteration 3: refinement and confirmation

The L9 kept 30 neurons and moved to a learning rate of 0.005, dropout of 0.5 and weight decay of 0.3. All three are at the edge of the refined range, so better values may lie outside it; we did not extend the search.

| Confirmation run (new folds, new seeds) | Accuracy, single | Accuracy, ensemble | Log-loss, ensemble | S/N gain, single |
|---|---|---|---|---|
| Article-style ANN | 96.5% | 96.8% | 0.096 | reference |
| Taguchi L18 | 97.3% | 97.8% | 0.080 | −0.6 dB |
| Taguchi L18 + L9 | 97.4% | 97.7% | 0.078 | +1.3 dB |

**The confirmation contradicts the Taguchi prediction.** The additive model predicted a gain of 2.8 dB for the L18 optimum. The observed gain was −0.6 dB, although accuracy improved.

The cause can be measured. The median fold log-loss fell from 0.101 to 0.067, but five malignant patients out of 455 account for 55% of the total loss. S/N squares the loss, so a few confidently wrong predictions decide it. The refined network, more strongly regularised, is less extreme on these patients and recovers a positive gain. It satisfied the rule and was accepted.

Compared with the article-style ensemble, the final ensemble gains 0.9 points of accuracy (p = 0.34) and 0.018 in log-loss (p = 0.19). Neither difference is statistically significant.

### 7.5 Decision threshold and cost of errors

![Cost curve](../results/figures/04_cost_curve.png)

*Figure 4. Expected cost on out-of-fold development predictions when a missed cancer costs ten false alarms.*

| Cost of one missed cancer | Threshold | Accuracy | Recall | Specificity |
|---|---|---|---|---|
| 1 false alarm | 0.49 | 97.7% | 95.7% | 98.9% |
| 5 or 10 false alarms | 0.22 | 96.8% | 97.8% | 96.1% |
| 20 false alarms | 0.15 | 95.8% | 98.0% | 94.5% |

Maximising accuracy treats both errors as equal, which is not the clinical reality. Moving the threshold to 0.22 costs about one point of accuracy and removes about half of the missed cancers in these out-of-fold predictions. The threshold was chosen on the same predictions, so this gain is somewhat optimistic; on the test set it found one of the two missed cancers (section 7.6). The ratio of ten is our assumption. In practice, clinicians should set it.

### 7.6 Test set

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FP | FN |
|---|---|---|---|---|---|---|---|
| **Taguchi ANN, threshold 0.50** | **98.2%** | 100% | 95.2% | 0.976 | 0.997 | 0 | 2 |
| Taguchi ANN, threshold 0.22 | 99.1% | 100% | 97.6% | 0.988 | 0.997 | 0 | 1 |
| Article-style ANN | 98.2% | 100% | 95.2% | 0.976 | 0.997 | 0 | 2 |
| SVM (RBF) | 97.4% | 100% | 92.9% | 0.963 | 0.993 | 0 | 3 |
| Random forest | 97.4% | 100% | 92.9% | 0.963 | 0.994 | 0 | 3 |
| Logistic regression | 96.5% | 97.5% | 92.9% | 0.951 | 0.996 | 1 | 3 |

![Confusion matrices](../results/figures/06_confusion_matrix.png)

*Figure 5. Test-set confusion matrices at the default and the cost-based threshold.*

![ROC curves](../results/figures/07_roc_curve.png)

*Figure 6. Top-left corner of the ROC curves. The two ANN curves coincide.*

Our main result is the first row, because 0.50 is the threshold set in advance for the accuracy objective. The second row shows the effect of the cost-based threshold: one more cancer found, at no cost in this sample.

The 95% intervals are wide: accuracy 93.8 to 99.5%, recall 84.2 to 98.7%, precision 91.2 to 100%, AUC 0.989 to 1.000. The models in this table differ by at most three patients, so **the test set cannot rank them**. In particular, the tuned network and the article-style network make the same number of errors.

**The two missed cancers.** Patient 73 receives a probability of 0.04. Its features are close to average (worst area slightly below the mean), so it looks benign to every threshold we would use. Patient 205 receives 0.49, a borderline case that the lower threshold catches.

### 7.7 Nested cross-validation

Every patient is predicted once by a model that was tuned and trained without them. This evaluates the L18 tuning procedure, not the saved final model: the L9 refinement is skipped, and each outer fold selects its own settings.

| Model | Accuracy (mean ± SD) | Precision | Recall | F1 | ROC-AUC | Errors (FP + FN) | p vs. tuned ANN |
|---|---|---|---|---|---|---|---|
| **Taguchi ANN** | **97.9 ± 1.3%** | 99.1% | 95.3% | 0.971 | 0.996 | 12 (2 + 10) | |
| SVM (RBF) | 97.7 ± 1.6% | 98.2% | 95.7% | 0.969 | 0.995 | 13 (4 + 9) | 1.00 |
| Logistic regression | 97.4 ± 1.9% | 99.1% | 93.9% | 0.963 | 0.996 | 15 (2 + 13) | 0.38 |
| Article-style ANN | 96.8 ± 1.8% | 97.8% | 93.9% | 0.956 | 0.995 | 18 (5 + 13) | 0.07 |
| Random forest | 95.6 ± 1.8% | 95.1% | 93.4% | 0.940 | 0.989 | 25 (11 + 14) | 0.015 |

- **The best single estimate of the performance of our approach is 97.9%** (95% interval 96.4 to 98.8%), because it uses all patients. The test-set figure is consistent with it.
- **The tuned ANN improves on the article-style ANN** by 6 patients. With p = 0.07, this is suggestive and not conclusive.
- **It does not beat the SVM or logistic regression.** The random forest is the only model that is clearly worse, before any correction for multiple comparisons.
- **The Taguchi selection is stable where it matters.** All five outer folds chose one layer, 30 neurons, tanh and standard scaling. Learning rate, batch size, dropout and weight decay varied, which agrees with their small effects.
- **Five patients are misclassified by all five models.** No model choice helps them. Better measurements or additional examinations would be needed.

### 7.8 Comparison with the reference article

| | Rahman et al. (2021) | This project |
|---|---|---|
| Tuned factors | Neurons, data partition | Eight factors |
| Design | One-factor sweep | L18, L9 and confirmation run |
| Robustness measure | None reported | S/N over folds and seeds |
| Best network | 15 sigmoid neurons | 30 ReLU neurons, dropout, weight decay, ensemble of ten |
| Test result | 98.8% (168/170) | 98.2% (112/114) |
| Cross-validation | 98.7% (10-fold) | 97.9% (nested, 5-fold) |

Our figures are slightly lower, but the intervals overlap widely (95.8 to 99.7% against 93.8 to 99.5% on the test sets). Part of the gap may come from the protocol: the article selects the network size and the partition by their performance, which makes the reported figure optimistic (Cawley and Talbot, 2010). The article-style network obtains 96.8% in our nested protocol. We re-implemented it from the article's description, not from the original MATLAB code, so small differences in training may also contribute.

## 8. Conclusion

**Main findings**

1. A small, regularised ANN ensemble classifies WDBC with about 98% accuracy and an AUC of 0.996 to 0.997.
2. The Taguchi method was a cheap and interpretable *screening* tool. It identified network depth, width and scaling as the factors that matter. Its quantitative prediction failed, which shows why the confirmation run is indispensable.
3. The "optimal" 15 neurons of the article is not distinguishable from any size between 2 and 20 under repeated evaluation.
4. The choice of decision threshold affects patients more than the choice of architecture.

**Limitations**

- The data are small, from one hospital and from the 1990s. Performance elsewhere is unknown.
- Nested cross-validation repeats the L18, but not the L9 or the choice of factor levels, which were set after seeing development data. A small optimism remains.
- The L18 confounds interactions with main effects, and S/N on log-loss depends on a few patients.
- The cost ratio of ten is an assumption.
- The features come from semi-manual outlines of the nuclei. The model does not see images.
- This is a course project, not a medical device.

**Future work.** External validation on another hospital's data; probability calibration; referral of uncertain cases to an expert, which would address patients like 205; an array that can estimate selected interactions; a direct comparison with Bayesian optimisation at equal budget.

## 9. References

1. Rahman MA, Muniyandi RC, Albashish D, Rahman MM, Usman OL (2021). Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer. *PeerJ Computer Science* 7:e344. doi:10.7717/peerj-cs.344 (**reference article**)
2. Wolberg W, Street N, Mangasarian O (1995). Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning Repository. <https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic>
3. Street WN, Wolberg WH, Mangasarian OL (1993). Nuclear feature extraction for breast tumor diagnosis. *Proc. SPIE* 1905:861–870. doi:10.1117/12.148698
4. Mangasarian OL, Street WN, Wolberg WH (1995). Breast cancer diagnosis and prognosis via linear programming. *Operations Research* 43(4):570–577. doi:10.1287/opre.43.4.570
5. Agarap AF (2018). On breast cancer detection: an application of machine learning algorithms on the Wisconsin diagnostic dataset. *Proc. ICMLSC 2018*. doi:10.1145/3184066.3184080
6. Aalaei S, Shahraki H, Rowhanimanesh A, Eslami S (2016). Feature selection using genetic algorithm for breast cancer diagnosis. *Iranian Journal of Basic Medical Sciences* 19(5):476–482. *
7. Abdar M et al. (2020). A new nested ensemble technique for automated diagnosis of breast cancer. *Pattern Recognition Letters* 132:123–131. *
8. Quy HD, Van Kien C, Anh HPH, Son NN (2020). Machine learning-based evolutionary neural network approach applied in breast cancer tumor classification. Springer, 72–83. *
9. Salama G, Abdelhalim M (2012). Breast cancer diagnosis on three different datasets using multi-classifiers. *Int. J. Comput. Inf. Technol.* 1(1):36–43. *
10. Xue B, Zhang M, Browne WN (2014). Particle swarm optimisation for feature selection in classification. *Applied Soft Computing* 18:261–276. *
11. Zheng B, Yoon SW, Lam SS (2014). Breast cancer diagnosis based on feature extraction using a hybrid of K-means and support vector machine algorithms. *Expert Systems with Applications* 41(4):1476–1482. *
12. Khaw JFC, Lim BS, Lim LEN (1995). Optimal design of neural networks using the Taguchi method. *Neurocomputing* 7(3):225–245. *
13. Peterson GE, St. Clair DC, Aylward SR, Bond WE (1995). Using Taguchi's method of experimental design to control errors in layered perceptrons. *IEEE Trans. Neural Networks* 6(4):949–961. *
14. Packianather MS, Drake PR, Rowlands H (2000). Optimizing the parameters of multilayered feedforward neural networks through Taguchi design of experiments. *Quality and Reliability Engineering International* 16(6):461–473. *
15. Kim YS, Yum BJ (2004). Robust design of multilayer feedforward neural networks: an experimental approach. *Engineering Applications of Artificial Intelligence* 17(3):249–263. *
16. Box G (1988). Signal-to-noise ratios, performance criteria, and transformations. *Technometrics* 30(1):1–17. doi:10.1080/00401706.1988.10488313
17. Nadeau C, Bengio Y (2003). Inference for the generalization error. *Machine Learning* 52:239–281. doi:10.1023/A:1024068626366
18. Cawley GC, Talbot NLC (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *JMLR* 11:2079–2107.
19. Srivastava N, Hinton G, Krizhevsky A, Sutskever I, Salakhutdinov R (2014). Dropout: a simple way to prevent neural networks from overfitting. *JMLR* 15:1929–1958.
20. Loshchilov I, Hutter F (2019). Decoupled weight decay regularization. *ICLR*. arXiv:1711.05101
21. Glorot X, Bengio Y (2010). Understanding the difficulty of training deep feedforward neural networks. *AISTATS*, 249–256.
22. He K, Zhang X, Ren S, Sun J (2015). Delving deep into rectifiers. *ICCV*, 1026–1034. doi:10.1109/ICCV.2015.123
23. Lakshminarayanan B, Pritzel A, Blundell C (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*. arXiv:1612.01474
24. Yeo IK, Johnson RA (2000). A new family of power transformations to improve normality or symmetry. *Biometrika* 87(4):954–959. doi:10.1093/biomet/87.4.954

\* Cited through the reference article; read the original before quoting it further.

## Appendix A. Week 13 validation

This section stands alone and answers the six points of the validation session.

**1. Topic and objectives.** Classify breast masses as benign or malignant with an ANN. Maximise accuracy, make the model stable with the Taguchi method, and evaluate it honestly, with attention to missed cancers.

**2. Reference article and contributions.** Rahman et al. (2021), PeerJ Computer Science. They select the number of hidden neurons with a Taguchi-inspired experiment, find 15 neurons with a 70/15/15 split, and report 98.8% accuracy, above 20 classical classifiers and seven published results. We build on the idea of a designed experiment, and extend it from network size to eight factors with S/N ratios.

**3. Dataset.** WDBC from UCI: 569 patients, 30 numeric features of cell nuclei, 357 benign and 212 malignant, no missing values. Scaling is required because feature ranges differ by a factor above 100,000. Outliers are kept because they characterise malignant cases.

**4. Methodology and algorithms.** A feed-forward ANN with binary cross-entropy, AdamW, dropout, weight decay and early stopping. A Taguchi L18 array screens eight factors using S/N ratios over data folds and weight seeds. An L9 refines the numeric factors, and a confirmation run checks the outcome. Logistic regression, SVM and random forest serve as comparisons.

**5. Implementation plan.**

| Step | Work | Output |
|---|---|---|
| 1 | Load and audit the data | Preprocessing decisions |
| 2 | Lock the test set, build the cross-validation folds | Leakage-free protocol |
| 3 | Article-style baseline and neuron sweep | Reference performance |
| 4 | Taguchi L18, ANOVA, L9, confirmation | Tuned configuration |
| 5 | Threshold selection, final test, nested cross-validation | Results |
| 6 | Notebook, report, slides, README | Deliverables |

**6. Evaluation strategy.** Accuracy, precision, recall, F1-score, confusion matrix and ROC-AUC on 114 patients used once. Nested cross-validation on all 569 patients for comparisons between models. Confidence intervals and paired tests, with malignant as the positive class.
