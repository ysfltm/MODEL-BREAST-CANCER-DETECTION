# The project explained, step by step

This guide explains what every part of the project does and why. Read it to understand and defend the work. The formal report is `report.pdf`.

**Contents:** 1. The problem · 2. Basic ideas · 3. The data · 4. Preprocessing · 5. Splitting the data · 6. The network · 7. How training works · 8. Every hyperparameter · 9. The Taguchi method · 10. The experiment, step by step · 11. Evaluation · 12. Results · 13. The code · 14. Questions you may be asked

## 1. The problem

A doctor takes a few cells from a breast lump with a thin needle. A computer measures the cell nuclei in a picture of that sample. Our task is to predict from those measurements whether the lump is **benign** (not cancer) or **malignant** (cancer).

This is **binary classification**: 30 numbers go in, one probability of malignancy comes out.

The project goals are high accuracy, an ANN as the model, the Taguchi method to choose its settings (following the reference article by Rahman et al., 2021), and an honest estimate of how well it works.

## 2. Basic ideas

| Term | Meaning |
|---|---|
| Neuron | Multiplies each input by a weight, adds them up with a bias, then applies an activation function. |
| Layer | A group of neurons that receive the same inputs. |
| Weights | The numbers the network learns. |
| Hyperparameter | A setting *we* choose before training, such as the number of neurons. |
| Loss | A number measuring how wrong the predictions are. Training makes it smaller. |
| Epoch | One pass through all training patients. |
| Overfitting | Memorising the training patients instead of learning a general rule. |
| Fold | One of several equal parts of the data, used in turn for checking. |
| Seed | A number that fixes the random choices, so that a run can be repeated. |
| Ensemble | Several models whose predictions are averaged. |

## 3. The data

The Wisconsin Diagnostic Breast Cancer (WDBC) dataset from the UCI repository has **569 patients**: 357 benign and 212 malignant.

Ten properties of the nuclei are measured: radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension. Each appears three times:

- **mean:** the average over the nuclei in the picture;
- **se:** the standard error, meaning how much they vary;
- **worst:** the average of the three largest values.

That gives 10 × 3 = **30 features**. There is also a patient ID and the diagnosis.

The loading code checks a fingerprint (SHA-256) of the file and warns if it differs from the UCI original. It encodes malignant as 1 and benign as 0, so "positive" always means cancer.

## 4. Preprocessing

Preprocessing was decided from an audit of the data, not by habit.

| Step | What we found | What we did and why |
|---|---|---|
| Missing values | None | Nothing to fill in. |
| Zeros | 13 patients have zero concavity, all benign | Kept. A nucleus with no hollow part really has zero concavity. |
| Duplicates | None | Nothing to remove. |
| Patient ID | Present | **Removed.** It says nothing about the cells, and a network could memorise it. |
| Scale | The largest feature maximum is 142,560 times the smallest | **Scaled.** Without this, large features such as area swamp small ones. |
| Outliers | 54% of malignant patients have one, against 16% of benign | Kept. Unusually large or irregular nuclei are a sign of cancer. |
| Class balance | 63% benign, 37% malignant | Mild. We keep the same ratio in every split. We did not use SMOTE, which creates artificial patients. |
| Correlated features | 21 pairs with a correlation above 0.9 | Kept. This hardly harms prediction with a regularised network. |

**Why scaling matters here:** without it, the network predicted "benign" for every patient and scored 62.6%, which is just the share of benign patients. With it, 96.6%.

**Which scaler?** We let the experiment decide between three:

- **Standard:** subtract the mean, divide by the standard deviation. **This one won.**
- **Robust:** uses the median and the middle half of the data, so outliers influence it less.
- **Power (Yeo-Johnson):** also reshapes lopsided features to look more bell-shaped. We standardise first, because applying it directly to features near 0.01 gave unstable results.

The article-style network uses min-max scaling to [-1, 1], which is MATLAB's default.

**No data leakage:** the scaler learns its mean and spread only from the rows used to update the weights. It never sees the patients used for stopping, scoring or testing.

## 5. Splitting the data

If a model is judged on patients that influenced it, the score is too good. So each decision uses separate patients.

1. **Test set: 114 patients (20%).** Locked away before any modelling. Used once, at the very end. (The descriptive data audit looked at all 569 patients before this split.)
2. **Development set: 455 patients (80%).** Used for every choice.
3. Inside development, **5-fold cross-validation**: train on 4 parts, score on the 5th, and rotate.
4. Inside each training part, **15% is held back** to decide when to stop training. The other 85% updates the weights.

All splits are **stratified**, meaning each part keeps about 37% malignant.

**Why 80/20 instead of the article's 70/15/15?** A validation set of 85 patients is very small: one patient is worth 1.2 points. Cross-validation lets all 455 patients take a turn.

## 6. The network

The final model:

| Part | Choice |
|---|---|
| Input | 30 scaled features |
| Hidden layer | 30 neurons, ReLU activation |
| Dropout | 0.5 |
| Output | 1 neuron, sigmoid, giving the probability of malignancy |
| Weights to learn | 961: (30 × 30 + 30) in the hidden layer, plus (30 + 1) at the output |
| Ensemble | 10 such networks, probabilities averaged |

**Why one output instead of the article's two (softmax)?** With two classes, the two forms are mathematically equivalent. One output is simpler.

**Why an ensemble?** A single network's result changes with its random starting weights. Averaging ten reduces that luck.

**Why PyTorch?** The project trains about 2,500 networks. In PyTorch we could stack many copies of a network and train them in one pass, so the whole study runs in 11 to 13 minutes on a laptop. A test checks that the stacked version learns the same weights as an ordinary PyTorch network.

## 7. How training works

1. Start with small random weights.
2. Take a small group of patients (a **batch**).
3. Predict their probabilities.
4. Measure the error with **binary cross-entropy**, which punishes confident wrong answers heavily.
5. Compute how each weight contributed to the error (**backpropagation**).
6. Nudge the weights to reduce the error (the **optimiser**).
7. Repeat for all batches; that is one epoch.
8. After each epoch, check the loss on the held-back 15%. If it has not improved for 20 epochs, stop and go back to the best weights.

## 8. Every hyperparameter

### 8.1 Chosen by the experiment

The "levels" are the values the experiment was allowed to choose from. We picked the levels ourselves, to span from small to large around common practice.

| Hyperparameter | Values tried | Why these values | Final | What the results showed |
|---|---|---|---|---|
| Hidden layers | 1, 2 | The article uses 1; we checked whether depth helps | **1** | One layer was clearly better (20% of the effect). |
| Neurons | 8, 15, 30 (then 30, 45, 60) | Below, at and above the article's 15 | **30** | The most important factor (35%). |
| Activation | sigmoid, tanh, ReLU | The article's choice and the two common alternatives | **ReLU** | Weak effect (7%). |
| Learning rate | 0.003, 0.01, 0.03, then halved or doubled | Each level about 3 times the one before | **0.005** | Very weak effect in the first round (1%). |
| Batch size | 16, 32, 64 | Usual sizes for a few hundred patients | **16** | Weak (2%). |
| Dropout | 0, 0.2, 0.4, then 0.3 to 0.5 | From none to strong | **0.5** | Stronger was slightly better (4%). |
| Weight decay | 0.01, 0.1, 1.0, then 0.03 to 0.3 | Each level 10 times the one before | **0.3** | Moderate (7%). |
| Scaler | standard, robust, power | Three ways to treat outliers and shape | **standard** | Second most important (21%). |

The percentages are each factor's share of the variation in the first round (L18).

**What the two regularisers do.** *Dropout* switches off random neurons during training, so the network cannot rely on any single one. *Weight decay* keeps the weights small. Both reduce overfitting, which matters with 961 weights and only a few hundred patients.

**What the learning rate and batch size do.** The *learning rate* is the size of each correction: too large and training jumps around, too small and it is very slow. The *batch size* is how many patients are used for each correction.

### 8.2 Fixed by us

| Setting | Value | Reason |
|---|---|---|
| Optimiser | AdamW | Adapts the step for each weight and handles weight decay properly. The article-style baseline uses gradient descent with momentum (SGD). |
| Loss | Binary cross-entropy | The standard loss for yes/no problems; it gives usable probabilities. |
| Maximum epochs | 200 | An upper limit. Early stopping usually ends training sooner. |
| Patience | 20 epochs | Long enough to ride out small ups and downs. |
| Stopping share | 15% | The same proportion as the article's validation set. |
| Starting weights | He (ReLU), Glorot (others) | Standard rules that keep signals from fading or exploding. |
| Second layer | Half the first | A common narrowing shape, used when there are two layers. |
| Ensemble size | 10 | A practical number; we did not compare other sizes. |
| Folds | 5 | Each fold then has 91 patients. |
| Seed | 42 for splits | Any fixed number works; it makes runs repeatable. |

### 8.3 Adjusted after a trial run

Before the real study we ran a pilot on development patients only, and changed three things:

- the learning-rate levels moved from 0.001–0.01 to 0.003–0.03, because training was too slow at the low end;
- the epoch limit went from 400 to 200 and patience from 25 to 20, mainly to shorten run time;
- standardisation was added before the power transform, to make it stable.

The test set played no part in these changes.

## 9. The Taguchi method

### 9.1 The idea

Trying every combination of the eight factors means 2 × 3 × 3 × 3 × 3 × 3 × 3 × 3 = **4,374** combinations. The Taguchi method tries **18** carefully chosen ones.

It separates:

- **control factors:** what we can choose (the eight hyperparameters);
- **noise factors:** what we cannot control in real use (which patients are in training, the random starting weights).

The goal is a setting that is good **and** steady despite the noise.

### 9.2 The orthogonal array

The **L18** is a table of 18 runs. In it, every pair of factors shows all their level combinations equally often. That balance lets us average the runs at each level of one factor, while the other factors even out.

The article's Table 1 does not have this property: each run changes only the neuron count. We test both facts in code.

### 9.3 The signal-to-noise ratio

Each of the 18 runs is repeated 15 times: 5 folds × 3 seeds, for 270 trainings. The 15 losses become one score:

> S/N = -10 × log10(average of loss²)

**Higher is better.** It rises when the loss is low and when it does not swing much.

**Why use the loss and not accuracy?** With 91 patients per fold, accuracy moves only in steps of 1.1 points, so many networks tie. The loss changes smoothly.

### 9.4 Choosing the levels

1. For each factor, average the S/N of the runs at each level.
2. Take the level with the highest average.
3. **ANOVA** shows how much of the variation each factor explains. Factors under 5% are treated as noise ("pooled").
4. Predict the S/N of the chosen combination by adding up the gains of the important factors.
5. **Confirm** it with a new experiment.

Step 5 is essential. The method assumes that factor effects simply add up, which is not always true.

## 10. The experiment, step by step

**Iteration 0: a baseline like the article.** One layer of 15 sigmoid neurons. Result: 96.6%. Without scaling: 62.6%.

**Iteration 1: only the number of neurons.** We tried 2, 5 and every size from 10 to 20. Between 10 and 20 the accuracy differed by 0.5 points, while repeats of one size varied by 1.6. So **15 is not special**.

**Iteration 2: the L18.** It chose 1 layer, 30 neurons, ReLU, learning rate 0.01, batch 16, dropout 0.4, weight decay 0.1 and standard scaling.

**Iteration 3: refinement.** A smaller array, the **L9** (9 runs, 4 factors), tried finer values around those choices: neurons, learning rate, dropout and weight decay.

**Confirmation.** The candidates were compared on new folds and new seeds. We set a rule beforehand: the refined network is accepted only if its S/N is better and its accuracy is at least as high. It passed.

The first-round prediction **failed**: predicted gain +2.8 dB, observed -0.6 dB. Five hard malignant patients caused 55% of the total loss, and squaring the loss magnifies them. After refinement the gain was +1.3 dB. Report this openly; it shows why confirmation runs exist.

**Threshold.** The network outputs a probability. By default, 0.50 or more means malignant. A missed cancer is worse than a false alarm, so we also assumed a miss costs as much as 10 false alarms. On development patients, the cheapest threshold was **0.22**. The factor 10 is our assumption, not a medical standard.

**Final test.** The model was trained on all 455 development patients and applied to the 114 test patients.

**Nested cross-validation.** To check that the result is not luck of one split, all 569 patients are divided into 5 parts. For each, the whole L18 study is repeated using only the other 4. Every patient is predicted once by a model that never saw them. The L9 step is left out to save time.

**Comparison models.** Logistic regression (a weighted sum), SVM (a curved boundary with a wide margin) and random forest (many decision trees). Each had a few settings tuned by cross-validation inside its training data, so the comparison is fair.

## 11. Evaluation

| Measure | Question it answers |
|---|---|
| Accuracy | What share of all predictions is right? |
| Recall (sensitivity) | What share of cancers is found? |
| Precision | When it says cancer, how often is that right? |
| Specificity | What share of benign cases is cleared? |
| F1-score | A single balance of precision and recall. |
| ROC-AUC | How well does it rank malignant above benign, at all thresholds? 1.0 is perfect. |
| Confusion matrix | The counts of each kind of right and wrong answer. |

A **95% confidence interval** shows the uncertainty of a score. A **p-value** says how often a difference at least this large would appear if two models were really equal. We use McNemar's test for two models on the same patients, and a corrected t-test for scores from overlapping folds.

## 12. Results

**Test set (114 patients, 42 with cancer):** 72 benign correct, 0 false alarms, 40 cancers found, 2 missed.

| | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Test set, threshold 0.50 | 98.2% | 100% | 95.2% | 0.976 | 0.997 |
| Test set, threshold 0.22 | 99.1% | 100% | 97.6% | 0.988 | 0.997 |
| Nested cross-validation | 97.9% | 99.1% | 95.3% | 0.971 | 0.996 |

![Confusion matrices](../results/figures/06_confusion_matrix.png)

**Errors in nested cross-validation (of 569):** tuned ANN 12, SVM 13, logistic regression 15, article-style ANN 18, random forest 25.

What you may claim:

- The model is about 98% accurate on this dataset.
- It made fewer errors than the article-style network, but the evidence is not conclusive (p = 0.07).
- It is **not** shown to be better than an SVM or logistic regression.

What you may not claim: that it is ready for patients. The data are small, old and from one hospital.

## 13. The code

| File | What it does |
|---|---|
| `breast_cancer_ann_taguchi.ipynb` | Everything in one notebook for Colab |
| `src/wdbc_ann.py` | The functions: data, network, training, Taguchi, metrics, plots |
| `src/experiment.py` | Runs the steps of section 10 in order |
| `tests/` | 24 automatic checks, for example that the arrays are orthogonal and that no leakage occurs through the scaler |
| `tools/build_notebook.py` | Creates the notebook from the two source files |
| `tools/build_report.py` | Creates the PDF files |
| `tools/check_shuffled_labels.py` | Leakage check: with shuffled labels, performance must fall to chance |
| `results/` | Figures, all numbers (`metrics.json`) and the saved model |

To run in Colab: upload the notebook, then choose **Runtime > Run all**.

## 14. Questions you may be asked

**Why 30 neurons?** It was the best of 8, 15 and 30 in the L18, and the refinement with 45 and 60 did not move away from it.

**Why ReLU?** It had the best average in the L18, but the effect was small. Tanh did about as well and was chosen in all five nested folds.

**Why dropout 0.5?** Stronger regularisation gave slightly better S/N, and the refinement selected 0.5 from 0.3, 0.4 and 0.5. It is the highest value we tried, so a higher one was not tested. The same holds for weight decay (0.3, the highest in the refinement) and the learning rate (0.005, the lowest).

**Why is your score below the article's 98.8%?** The uncertainty ranges overlap widely, and our test set played no part in choosing the model.

**Why use an ANN if an SVM is as good?** The project asks for an ANN. For this dataset alone, a simpler model would be a reasonable choice.

**Why did the Taguchi prediction fail?** It assumes effects add up, and our score depended heavily on a few hard patients.

**What would you improve?** Test on data from another hospital, check whether the probabilities are well calibrated, and send uncertain cases to a doctor.
