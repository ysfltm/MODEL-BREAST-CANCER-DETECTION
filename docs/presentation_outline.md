# Presentation outline

12 slides, about 12 minutes, plus questions. Each slide has its message as the title. Figures are in `results/figures/`.

| # | Guideline item | Slide | Time |
|---|---|---|---|
| 1–2 | Problem statement and objectives | Title, problem | 1.5 min |
| 3–4 | Scientific article and related work | Article, critical reading | 2 min |
| 5 | Dataset | Data and preparation | 1 min |
| 6–7 | Methodology | Protocol, Taguchi | 2.5 min |
| 8 | Implementation and architecture | Network and code | 1 min |
| 9–11 | Experimental results | Neurons, Taguchi, final evaluation | 3 min |
| 12 | Discussion and conclusion | Findings and limits | 1 min |

## 1. Breast cancer classification with a Taguchi-tuned neural network

- Yassine Raddadi, Youssef Litaiem, Dhia Raddaoui, Anas Nafti, Nada Ben Rhouma, Mohamed Jemili
- Advanced Machine Learning, 28 December 2026

## 2. A missed cancer and a false alarm do not cost the same

- Task: 30 cell measurements → benign or malignant
- Goals: high accuracy, stable training, honest evaluation
- **Say:** accuracy treats both errors as equal, and we come back to this at the end.

## 3. The reference article selects 15 neurons and reports 98.8%

- Rahman et al. (2021), PeerJ Computer Science
- One hidden layer, 10 to 20 neurons, four data partitions
- Related work on the same data: 93 to 98.2%
- **Say:** the valuable idea is to treat network design as an experiment.

## 4. We keep the idea and strengthen the design

- The article's array tests one factor at a time and reports no S/N ratio
- Its test set has 170 patients: its lead over the next method equals one patient
- Our extension: eight factors, a true orthogonal array, S/N ratios, confirmation run
- **Visual:** two-column comparison table (report, section 7.8)

## 5. The data are clean but need scaling

- 569 patients, 357 benign and 212 malignant, no missing values
- Without scaling the network fails: 62.6% against 96.6%
- Outliers kept: 54% of malignant patients have one
- **Figure:** `01_data_overview.png`

## 6. The test set is locked before any tuning

- 455 development patients, 114 test patients
- Separate data for training, early stopping, scoring and final test
- Nested cross-validation on all 569 for model comparison
- **Visual:** simple flow diagram of the split

## 7. Taguchi tests 8 factors with 18 runs instead of 4,374

- Control factors: what we choose. Noise factors: data fold and initial weights
- S/N = −10 log₁₀(mean(loss²)): rewards a low *and* steady loss
- **Say:** each run is repeated 15 times under different noise.

## 8. The final model is ten small networks, averaged

- 30 inputs → 30 ReLU neurons → 1 sigmoid output, 961 weights each
- Dropout 0.5, weight decay 0.3, early stopping
- PyTorch, fixed seeds, unit tests, runs in Colab
- **Visual:** network sketch

## 9. Fifteen neurons is not special

- 0.5 points between sizes, 1.6 points of noise
- **Figure:** `02_neuron_sweep.png`

## 10. Width, scaling and depth matter most, but the prediction failed

- These three factors explain 75% of the S/N variance
- Predicted gain +2.8 dB, confirmed −0.6 dB, after refinement +1.3 dB
- Five hard patients cause about half of the loss
- **Figure:** `03_main_effects.png`
- **Say:** this is why a confirmation run is part of the method.

## 11. About 98% accuracy, level with an SVM

- Test: 112 of 114 correct, recall 95.2%, precision 100%, AUC 0.997
- Nested, errors in 569: ANN 12, SVM 13, logistic regression 15, article-style 18, random forest 25
- Threshold 0.22 instead of 0.50: test recall rises to 97.6%
- **Figure:** `06_confusion_matrix.png`

## 12. Conclusion

- The tuned ANN makes fewer errors than the article-style ANN (12 against 18, p = 0.07): suggestive, not proven
- Taguchi is good for screening, and must be confirmed
- The decision threshold matters more for patients than the architecture
- Limits: small, old, single-hospital data. Next: external validation, referral of uncertain cases

## Likely questions

| Question | Short answer |
|---|---|
| Why is your accuracy below 98.8%? | The intervals overlap (93.8–99.5% and 95.8–99.7%), and our test set played no part in choosing the model. |
| Why use an ANN if an SVM is as good? | The project asks for an ANN. For this dataset alone, the simpler SVM or logistic regression is a reasonable choice, and we say so. |
| Why log-loss for the S/N ratio? | Accuracy on 91 patients moves in 1.1-point steps, which hides differences. |
| Why not SMOTE? | 63/37 is mild. The threshold handles unequal costs without inventing patients. |
| Why keep outliers? | They are mostly malignant cases, so they are signal. |
| Did the test set influence your choices? | No. The configuration, both thresholds and the ensemble size were fixed before it was used. |
| What does p = 0.07 mean? | If both networks were equally good, a difference at least this large would appear about 7 times in 100. |
| What is an orthogonal array? | A table of runs in which every pair of factors shows all level combinations equally often. |
| Why did the S/N prediction fail? | It assumes factors add up, and S/N on squared loss depends on a few very hard patients. |
