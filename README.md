# Age_SocialMedia_FDC
Fundamental Data Science Project

How well does age predict which social media platforms people use? We combine the Pew NPORS 2025
and ANES 2020-2022 surveys, clean and integrate them, and compare an interpretable model (logistic
regression) with a black box model (random forest) explained with SHAP.

- Main notebook: `Age_Social_Media_FDC/Age_Social_Media_Analysis.ipynb`
- Bonus program: `Age_Social_Media_FDC/social_media_advisor.py`

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd Age_Social_Media_FDC
jupyter notebook Age_Social_Media_Analysis.ipynb      # then Kernel > Restart & Run All
python3 social_media_advisor.py                       # bonus program
```

See `RUNBOOK.md` for the full setup and common problems, and `CODE_WALKTHROUGH.md` for what each
part of the code does.
