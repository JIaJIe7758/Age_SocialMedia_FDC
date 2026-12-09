# Age_SocialMedia_FDC
Fundamental Data Science Project

## Setup (once)

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Social media advisor

Asks for your age (and optionally gender, education, area and goal) and shows which
platforms people like you use.

```bash
source .venv/bin/activate
cd Age_Social_Media_FDC
python3 social_media_advisor.py                                   # asks the questions
python3 social_media_advisor.py --age 22 --gender woman --goal connect
python3 social_media_advisor.py --evaluate                        # model AUC per platform
```

Goals: `connect`, `news`, `video`, `learn`.
