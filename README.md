# When should a growing learning platform switch its learner model?

Code, data and results for the paper *"When Should a Growing Learning Platform Switch Its Learner Model? A Cohort-Based Evaluation on School Learner Data"* (A. Tileubay, Zh. Sadirmekova, Astana IT University; submitted to IEEE DG 2027).

A new adaptive learning platform has no interaction data at the start, so it cannot train a data-hungry learner model. The experiment simulates a platform that grows one class (cohort) of 25 learners at a time. After every class, each candidate model is retrained on all learners seen so far and predicts the answers of the next class, which it has never seen. Six strategies for choosing the model are compared over 525 learners and eleven arrival orders.

**Main result.** A threshold rule (BKT with literature parameters at the start, logistic regression after 25 learners, XGBoost after 100 learners) reached a pooled AUC of 0.730, within 0.001 of a hindsight oracle and better than every single-model strategy. Choosing the model by its AUC on the previous class was less accurate in the first 100 learners.

## Candidate models

| Id | Model | Training data needed |
| --- | --- | --- |
| M1 | Bayesian Knowledge Tracing, literature parameters (prior 0.10, learn 0.25, guess 0.20, slip 0.10) | none |
| M2 | BKT, four parameters fitted per skill by bounded maximum likelihood | yes |
| M3 | Logistic regression: skill + log counts of earlier correct and incorrect answers on the skill | yes |
| M4 | XGBoost: skill, counts, last three answers on the skill, learner's overall success rate | yes |

M0 (skill mean) is also computed but is not part of the strategies.

## Folder structure

```
learner-model-switching/
├── README.md
├── requirements.txt
├── data/
│   └── assistments_2009_2010_skill_builder.zip   ASSISTments 2009-2010 (CSV inside)
├── src/
│   ├── learner_models.py      data cleaning, features, the models, metrics
│   ├── growth_experiment.py   cohort-based growth simulation -> work/growth_preds/
│   └── analyze_growth.py      strategies, Wilcoxon tests, sensitivity, figures
├── results/
│   ├── summary.csv                 Table I of the paper
│   ├── strategy_by_order.csv       every strategy x phase x arrival order
│   ├── stage_auc.csv               AUC of every model on every cohort
│   ├── stage_curve.csv             mean curve behind Fig. 1
│   ├── choices.csv                 model chosen by every strategy at every stage
│   ├── threshold_sensitivity.csv   data behind Fig. 2
│   └── tests.json                  Wilcoxon signed-rank tests (threshold rule vs. others)
└── figures/
    ├── fig_stage_auc.png      Fig. 1
    └── fig_threshold.png      Fig. 2
```

## How to reproduce

Python 3.10 or newer.

```bash
pip install -r requirements.txt
cd data && unzip assistments_2009_2010_skill_builder.zip && cd ..
python src/growth_experiment.py chrono 0 1 2 3 4 5 6 7 8 9   # about 10 minutes per order
python src/analyze_growth.py                                 # writes results/ and figures/
```

The orders can be run in parallel in separate terminals, for example `python src/growth_experiment.py 0 1 2` and `python src/growth_experiment.py 3 4 5`. Intermediate predictions go to `work/` (not tracked).

Random arrival orders use seeds 0-9; `chrono` orders learners by their first recorded response. XGBoost uses the seed of the order. Results in `results/` were produced with numpy 2, pandas 3, scikit-learn 1.9 and XGBoost 3.

## Dataset

ASSISTments 2009-2010 skill-builder data: middle-school mathematics practice. Each row is one learner's response to one problem. Learner ids are anonymous and the file contains no personal data. This copy is the one distributed with the pyBKT examples (`CAHLR/pyBKT-examples`, `data/as.csv`).

Original source: N. T. Heffernan and C. L. Heffernan, "The ASSISTments ecosystem," *International Journal of Artificial Intelligence in Education*, vol. 24, no. 4, pp. 470-497, 2014. Please follow the ASSISTments terms of use when reusing the data.

## Related repository

`src/learner_models.py` is taken unchanged from [learner-models-cold-start](https://github.com/SpaceT1/learner-models-cold-start), which compares the same models on fixed training-set sizes.
