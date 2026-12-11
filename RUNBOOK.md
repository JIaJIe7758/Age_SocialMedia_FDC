# Runbook

How to set up the project and run everything, from a fresh clone.

## 1. What you need

- Python 3.10 or newer (we used 3.11 and 3.14)
- Git
- About 500 MB free for the virtual environment

Check your Python version:

```bash
python3 --version        # Windows: python --version
```

On Mac the command is `python3`, not `python`. On Windows it is usually `python`.

## 2. Get the code

```bash
git clone https://github.com/JIaJIe7758/Age_SocialMedia_FDC.git
cd Age_SocialMedia_FDC
```

## 3. Create the environment (only once)

Mac / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

After this, every time you open a new terminal you only need the `activate` line.
You know it worked when the prompt starts with `(.venv)`.

## 4. Run the notebook

The notebook reads the data with relative paths (`Dataset/...`), so it has to be
started from inside the `Age_Social_Media_FDC` folder.

```bash
cd Age_Social_Media_FDC
jupyter notebook Age_Social_Media_Analysis.ipynb
```

Then in Jupyter: **Kernel > Restart & Run All**. The full run takes about one minute.

If you use VS Code instead, open the notebook and pick the `.venv` interpreter as the kernel
(top right, "Select Kernel").

To run it from the terminal without opening Jupyter:

```bash
cd Age_Social_Media_FDC
jupyter nbconvert --to notebook --execute --inplace Age_Social_Media_Analysis.ipynb
```

### What the run creates

| Folder | Files | Used for |
|---|---|---|
| `Output/` | `integrated_dataset.csv` | the final integrated dataset (both surveys, 10,772 rows) |
| `Output/` | `table_survey.csv`, `table_respondent.csv`, `table_platform_use.csv` | the three tables of the data model |
| `Output/` | `model_results_cv.csv`, `logistic_odds_ratios_pew.csv`, `shap_importance_pew.csv` | model results for the paper tables |
| `Output/` | `annex_original_*.csv`, `annex_extracted_*.csv`, `annex_integrated.csv` | excerpts for the paper annexes |
| `figures/` | `data_model.png`, `usage_by_age.png`, `model_comparison.png`, `lr_vs_rf_shap.png`, `shap_instagram_*.png` | charts for the paper and slides |

These files are overwritten every time the notebook runs.

## 5. Run the social media advisor (bonus)

```bash
cd Age_Social_Media_FDC
python3 social_media_advisor.py                                   # asks the questions one by one
python3 social_media_advisor.py --age 22 --gender woman --goal connect
python3 social_media_advisor.py --age 70 --education bachelor --metro non
python3 social_media_advisor.py --evaluate                        # accuracy (AUC) of its models
```

Options:

| Option | Values |
|---|---|
| `--age` | any whole number from 18 |
| `--gender` | `man`, `woman`, `other` |
| `--education` | `bachelor`, `some`, `high` (high school or less) |
| `--metro` | `metro`, `non` |
| `--goal` | `connect`, `news`, `video`, `learn` |

You only need to type the start of a value (`wo` works for `woman`). In the interactive mode
press Enter to skip any question except age.

It can also be used from the notebook (section 8 does this):

```python
from social_media_advisor import Advisor
advisor = Advisor()
advisor.show(22, gender="Woman", goal="connect")
advisor.ask_user()   # interactive version
```

## 6. Common problems

| Problem | Fix |
|---|---|
| `command not found: python` | use `python3` (Mac/Linux) |
| `ModuleNotFoundError: No module named 'pandas'` | the environment is not active: run the `activate` line from step 3 |
| `FileNotFoundError: Dataset/...` | you are in the wrong folder: `cd Age_Social_Media_FDC` first |
| Jupyter uses the wrong Python | in Jupyter/VS Code select the `.venv` kernel, or run `pip install ipykernel` inside the environment |
| `Activate.ps1 cannot be loaded` (Windows) | run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once |
| Results slightly different from the paper | make sure you ran the whole notebook from the top (Restart & Run All). All random steps use `random_state=42` |

## 7. Working on the notebook together

Only one person should edit the notebook at a time, otherwise one person's changes get lost
when the other uploads. Before editing, pull the latest version (`git pull`), and push or upload
as soon as you are done.
