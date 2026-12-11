# Code Walkthrough

This explains what each part of the code does and why, in the same order as the notebook
(`Age_Social_Media_FDC/Age_Social_Media_Analysis.ipynb`). For how to run it, see `RUNBOOK.md`.

## Project layout

```
Age_SocialMedia_FDC/
├── README.md
├── RUNBOOK.md                 how to install and run
├── CODE_WALKTHROUGH.md        this file
├── requirements.txt
└── Age_Social_Media_FDC/
    ├── Age_Social_Media_Analysis.ipynb   main notebook (all the analysis)
    ├── social_media_advisor.py           bonus program
    ├── Dataset/                          raw data (Pew and ANES csv files)
    ├── Info/                             codebooks of both surveys
    ├── Output/                           csv files created by the notebook
    └── figures/                          charts created by the notebook
```

## Research question

How well does age predict which social media platforms a person uses, and do gender,
education and metro area add anything? We treat it as a classification problem: for each
platform (Facebook, Instagram, Snapchat, Twitter/X) predict Yes/No.

---

## Notebook, section by section

### Introduction and Ethics
Text only. States the question, the goal, the two datasets and the notebook structure, then
discusses privacy, bias, fairness, transparency and accountability.

### 1. Data Import
Loads the libraries and the two csv files. ANES needs `encoding="cp1252"` because it has
Windows-1252 characters. Also creates the `Output/` and `figures/` folders.

### 2. Data Exploration
- **2.1 / 2.2:** shape, first rows and `info()` of each survey.
- **2.3 Summary of both datasets:** one table comparing size, fieldwork dates, age variable,
  missing value codes and weights. It also counts the `#NULL!` text cells in ANES (an SPSS
  export leftover that makes some columns load as text).
- **Selection of columns:** we keep 10 columns per survey: the ID, age, gender, education,
  metro area, the four platform questions and the survey weight. Pew also keeps `EMINUSE`
  (internet use), needed for the missing data step.
- **Missing values and response codes:** shows that the data looks complete but hides missing
  answers behind codes (`99` in Pew, `-7` and `-1` in ANES).

### 3. Data Cleaning & Type Parsing
Each sub-section turns one variable into the same labels in both surveys:

| Section | What happens |
|---|---|
| 3.1 Age | Pew codes 1-4 become `18–29`, `30–49`, `50–64`, `65+`. ANES exact ages are cut into the same groups with `pd.cut`. |
| 3.2 Gender | 1/2(/3) become `Man`, `Woman` (`Other` only exists in Pew). |
| 3.3 Education | ANES has 5 levels, Pew 3. ANES 1-2, 3 and 4-5 are merged so both have the same 3 levels. Pew's order is reversed in the codes, so the mapping handles that. |
| 3.4 Social media | 1 = `Yes`, 2 = `No`, every other code becomes `NaN`. |
| 3.5 Metro | Pew 1/2 and ANES 1/0 become `Metropolitan` / `Non-metropolitan`. |
| 3.6 Weights | Both weights are renamed `survey_weight` (both have mean 1, so no rescaling). |
| 3.7 IDs | Checks that IDs are unique inside each survey. |

**3.8 Missing data strategy.** First a table of missing values per column and a check of who
skipped the social media questions. 199 Pew respondents skipped all four, and 165 of them do
not use the internet at all (mostly 65+). Three strategies are applied:
1. Logical imputation: offline people are set to `No` on every platform (they cannot use
   social media without the internet).
2. Other missing platform answers stay `NaN` and are left out per platform (charts) or dropped
   when that platform is the target (models).
3. Missing gender/education become an `Unknown` category in the models. Missing age is not
   imputed because age is the main variable.

**3.9 Duplicate detection with string similarity.** IDs being unique does not rule out the
same person appearing twice with two IDs, so we compare answers instead:
- `answer_strings()` joins all of a person's answers into one string (one token per question).
- `find_similar_pairs()` compares people only inside "blocks" with the same demographics
  (blocking, so we don't compare 12.6 million pairs) and scores each pair with
  `difflib.SequenceMatcher(...).ratio()`.
- Rule: similarity ≥ 0.98 means duplicate; 0.90–0.98 is shown for a manual check.
- `merge_duplicates()` keeps the record with fewer missing answers and drops the other.

Result: no pair reached 0.98 in either survey (highest 0.946 in Pew, 0.838 in ANES), so nothing
was merged. A histogram shows the similarity distribution, and the top Pew pairs are listed with
interview date and mode.

### 4. Integrated Data Model
A relational model with three tables, drawn with matplotlib (`figures/data_model.png`):
- `survey` (one row per survey)
- `respondent` (one row per person, key `record_id` = survey + original ID)
- `platform_use` (one row per person and platform, key `record_id` + `platform`)

`record_id` is needed because 1,566 ID numbers are used in both surveys for different people.
The `attribute_mapping` table lists every integrated attribute, its source column in each
survey and the operation applied (recode, bin, merge levels, concatenate, rename, wide to long).

### 5. Data Integration
- Stacks the two cleaned surveys into `survey_responses` (10,772 rows) with a `survey` column.
- Splits it into the three model tables and checks the keys (unique primary keys, every
  foreign key points to an existing row).
- Joins the three tables back together into `integrated` and checks that it has exactly the
  same answers as `survey_responses`.
- Saves the integrated dataset, the three tables and small excerpts (original, extracted,
  integrated) for the paper annexes to `Output/`.

### 6. Exploratory Data Analysis
All percentages are weighted with `survey_weight`. The data is first reshaped to one row per
person and platform (`melt`), then grouped:
- **By age group:** bar chart per platform, Pew vs ANES (`figures/usage_by_age.png`). Instagram,
  Snapchat and Twitter/X drop with age; Facebook peaks at 30–49.
- **By education:** heatmap. Weak effect except Twitter/X and Instagram (Pew).
- **By gender:** women use Facebook, Instagram and Snapchat more; men use Twitter/X more.
- **By metro area:** Instagram and Twitter/X are more metropolitan, Facebook less.

Each chart is followed by a short written summary of what it shows.

### 7. Predictive Modeling

**Walkthrough on one platform (Pew, Instagram):**
1. Age-only logistic regression with a 75/25 split, trained with survey weights, compared to a
   majority-class baseline, with a confusion matrix.
2. Adding gender, education and metro area (one-hot encoded).
3. ROC-AUC for both models.
4. Random forest with the same four features.
5. SHAP for the random forest: bar plot (global importance), beeswarm plot (direction of the
   effect) and a waterfall plot for one respondent (local explanation).

**Model performance across platforms and surveys.** `evaluate_models()` runs for each survey
and platform:
- 5-fold stratified cross-validation (mean and standard deviation over folds)
- survey weights used both for training (`sample_weight` in `fit`) and for scoring
- metrics: accuracy, balanced accuracy, F1 for "Yes", ROC-AUC (main metric)
- the Yes/No cut-off is the weighted share of users in the training folds instead of 0.5,
  because with 0.5 the models predicted "No" for everyone on Twitter/X

Models compared: majority baseline, logistic regression (age only), logistic regression (four
features), random forest (four features).

**Tuning the random forest.** Small grid over `min_samples_leaf` and `max_depth` on Pew
Instagram. Best: `min_samples_leaf=50`, `max_depth=6`, used for all platforms.

**Interpretable vs black box.**
- Odds ratios of the logistic regression against reference groups (18–29, Man, High school or
  less, Non-metropolitan), saved to `Output/logistic_odds_ratios_pew.csv`.
- SHAP for both models (`LinearExplainer` and `TreeExplainer`), summed per original variable and
  shown as a share of total importance, plus the Spearman correlation of the two rankings
  (`figures/lr_vs_rf_shap.png`).

**Results and Discussion** summarises the findings and limitations.

Main results:
- Age alone: ROC-AUC 0.62–0.80. Snapchat is the easiest platform to predict, Facebook and Twitter/X the hardest.
- Adding the other three features always helps a little (+0.011 to +0.045).
- Random forest = logistic regression (differences ≤ 0.004), and SHAP gives the same ranking for both
  (age, then gender), so the simpler model is recommended.

### 8. Bonus: Social Media Advisor
Imports `social_media_advisor.py` and shows two example users. See below.

### 9. Conclusions
Short answer to the research question and a list of the files the notebook produces.

---

## social_media_advisor.py

A separate program that asks for a user's age (and optionally gender, education, area and goal)
and shows which platforms people like them use.

| Part | What it does |
|---|---|
| `load_pew()` | reads Pew, uses `AGEGRP` (13 age groups of 5 years) and turns each group into its middle age, recodes demographics, applies the same "offline = No" rule as the notebook. Uses all 11 Pew platforms. |
| `load_anes()` | reads ANES with exact age and the 4 shared platforms, for the "then vs now" comparison. |
| `build_model()` | logistic regression where age goes through a spline (`SplineTransformer`) so the age curve can bend, plus one-hot demographics. |
| `train_models()` | one weighted model per platform. |
| `Advisor.predict()` | takes the real Pew respondents in the user's age group, replaces only the answers the user gave, predicts, and averages with the survey weights. This way a skipped question is averaged over real people instead of guessed. |
| `Advisor.show()` | prints the probability per platform, the likely platforms, the expected number of platforms, where the user's group is above average, the ANES 2020-22 vs Pew 2025 change, and suggested platforms for the chosen goal. |
| `goals` | our own list of which platforms fit each goal. The data is only used to order them by how many people of the same age use them. Truth Social is not suggested because it is tied to one political side. |
| `evaluate()` | held-out ROC-AUC per platform, age only vs age + demographics (`--evaluate`). |
| `ask_user()`, `ask_age()`, `ask_option()` | the interactive questions, with input checks (age must be 18 to 110). |

Under 18 is refused because both surveys only include adults.

## Libraries used

| Library | Used for |
|---|---|
| pandas, numpy | loading, cleaning, reshaping and joining the data |
| matplotlib, seaborn | all charts and the data model diagram |
| scikit-learn | one-hot encoding, splines, logistic regression, random forest, cross-validation, metrics |
| shap | explanations of the random forest and the comparison with the logistic regression |
| difflib (Python standard library) | string similarity for the duplicate detection |
| jupyter | running the notebook |
