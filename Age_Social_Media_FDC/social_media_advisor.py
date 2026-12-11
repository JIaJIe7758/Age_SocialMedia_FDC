# Social media advisor
# The user types their age (and optionally gender, education, area and goal)
# and we show which platforms people like them use, based on Pew NPORS 2025.
# ANES 2020-22 is used to compare with how it was a few years before.
#
# How to run (from the project folder):
#   python3 social_media_advisor.py
#   python3 social_media_advisor.py --age 22 --gender woman --goal connect
#   python3 social_media_advisor.py --evaluate

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer

folder = Path(__file__).parent
PEW_FILE = folder / "Dataset" / "NPORS_2025_for_public_release_FINAL.csv"
ANES_FILE = folder / "Dataset" / "anes_specialstudy_2020-2022_socialmedia_csv_20230705.csv"

pew_platforms = {
    "SMUSE_YT": "YouTube",
    "SMUSE_FB": "Facebook",
    "SMUSE_IG": "Instagram",
    "SMUSE_WA": "WhatsApp",
    "SMUSE_TT": "TikTok",
    "SMUSE_RD": "Reddit",
    "SMUSE_SC": "Snapchat",
    "SMUSE_X": "Twitter/X",
    "SMUSE_TH": "Threads",
    "SMUSE_BSK": "Bluesky",
    "SMUSE_TS": "Truth Social",
}

# only these 4 platforms are in both surveys
anes_platforms = {
    "profile_socmedia1_f": "Facebook",
    "profile_socmedia1_i": "Instagram",
    "profile_socmedia1_s": "Snapchat",
    "profile_socmedia1_t": "Twitter/X",
}

# AGEGRP in Pew is in 5 year bins, we use the middle of each bin as the age
# (80+ has no upper limit so we used 85)
agegrp_to_age = {1: 21, 2: 27, 3: 32, 4: 37, 5: 42, 6: 47, 7: 52,
                 8: 57, 9: 62, 10: 67, 11: 72, 12: 77, 13: 85}
agegrp_start = [18, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]

gender_codes = {1: "Man", 2: "Woman", 3: "Other"}
education_codes = {1: "Bachelor's or higher", 2: "Some college", 3: "High school or less"}
metro_codes = {1: "Metropolitan", 2: "Non-metropolitan"}
demographics = ["gender", "education", "metro"]

# Platforms we suggest for each goal. We picked these ourselves (not from the
# data), the data is only used to order them by how many people of the same
# age use them. Truth Social is not suggested because it is linked to one
# political side.
goals = {
    "connect": ("Keep in touch with family and friends",
                ["Facebook", "WhatsApp", "Instagram", "Snapchat"]),
    "news": ("News and discussion",
             ["Twitter/X", "Reddit", "Threads", "Bluesky", "Facebook"]),
    "video": ("Entertainment and videos",
              ["YouTube", "TikTok", "Instagram", "Snapchat"]),
    "learn": ("Learning and hobbies",
              ["YouTube", "Reddit"]),
}


def yes_no(column):
    # 1 = yes, 2 = no, anything else (99, -1, -7, empty) becomes NaN
    return pd.to_numeric(column, errors="coerce").map({1: 1, 2: 0})


def load_pew():
    pew = pd.read_csv(PEW_FILE)
    data = pd.DataFrame()
    data["agegrp"] = pew["AGEGRP"].replace(99, np.nan)
    data["age"] = data["agegrp"].map(agegrp_to_age)
    data["gender"] = pew["GENDER"].map(gender_codes)
    data["education"] = pew["EDUCCAT"].map(education_codes)
    data["metro"] = pew["METRO"].map(metro_codes)
    data["weight"] = pew["WEIGHT"]
    # people who don't use the internet at all skipped the social media
    # questions, we count them as "No" (same as in the notebook)
    offline = pew["EMINUSE"] == 2
    for code, name in pew_platforms.items():
        answer = yes_no(pew[code])
        answer[offline & answer.isna()] = 0
        data[name] = answer
    return data.dropna(subset=["age", "gender", "education", "metro"])


def load_anes():
    anes = pd.read_csv(ANES_FILE, encoding="cp1252", low_memory=False,
                       usecols=["profile_age", "weight_pre"] + list(anes_platforms))
    data = pd.DataFrame()
    data["age"] = pd.to_numeric(anes["profile_age"], errors="coerce")
    data["weight"] = pd.to_numeric(anes["weight_pre"], errors="coerce")
    for code, name in anes_platforms.items():
        data[name] = yes_no(anes[code])
    return data.dropna(subset=["age", "weight"])


def build_model(extra_columns):
    # age goes through a spline so the curve can go up and down with age
    # (for example Facebook is highest around 30-49, not at 18)
    steps = [("age", SplineTransformer(n_knots=5, degree=3, extrapolation="constant"), ["age"])]
    if extra_columns:
        steps.append(("demo", OneHotEncoder(handle_unknown="ignore"), extra_columns))
    return Pipeline([
        ("prep", ColumnTransformer(steps)),
        ("logreg", LogisticRegression(max_iter=2000)),
    ])


def train_models(data, platforms, extra_columns):
    models = {}
    for platform in platforms:
        rows = data.dropna(subset=[platform])
        model = build_model(extra_columns)
        model.fit(rows[["age"] + extra_columns], rows[platform].astype(int),
                  logreg__sample_weight=rows["weight"])
        models[platform] = model
    return models


def weighted_pct(data, platform):
    rows = data.dropna(subset=[platform])
    return np.average(rows[platform], weights=rows["weight"])


def find_agegrp(age):
    return int(np.searchsorted(agegrp_start, age, side="right"))


class Advisor:
    def __init__(self):
        print("Loading data and training models...")
        self.pew = load_pew()
        self.anes = load_anes()
        self.pew_models = train_models(self.pew, pew_platforms.values(), demographics)
        self.anes_models = train_models(self.anes, anes_platforms.values(), [])
        self.all_adults = pd.Series({p: weighted_pct(self.pew, p) for p in pew_platforms.values()})

    def predict(self, age, gender=None, education=None, metro=None):
        if age < 18:
            raise ValueError("The surveys only have adults (18+)")

        # If the user skips a question we don't want to guess one value for it.
        # So we take the real Pew respondents in the same age group, replace
        # only the answers the user gave, and average the predictions using
        # the survey weights.
        same_age = self.pew[self.pew["agegrp"] == find_agegrp(age)].copy()
        same_age["age"] = min(age, 85)
        if gender:
            same_age["gender"] = gender
        if education:
            same_age["education"] = education
        if metro:
            same_age["metro"] = metro

        X = same_age[["age"] + demographics]
        now = {}
        for platform, model in self.pew_models.items():
            probs = model.predict_proba(X)[:, 1]
            now[platform] = np.average(probs, weights=same_age["weight"])
        now = pd.Series(now).sort_values(ascending=False)

        # ANES model only uses age (the 2020 survey has fewer platforms)
        before = {}
        age_df = pd.DataFrame({"age": [min(age, 80)]})
        for platform, model in self.anes_models.items():
            before[platform] = model.predict_proba(age_df)[0, 1]

        return now, pd.Series(before)

    def show(self, age, gender=None, education=None, metro=None, goal=None):
        now, before = self.predict(age, gender, education, metro)

        extra = [x for x in [gender, education, metro] if x]
        print(f"\nAge {age}" + (f" ({', '.join(extra)})" if extra else ""))
        print("Probability of using each platform (Pew 2025):\n")
        for platform, p in now.items():
            print(f"  {platform:<13} {'#' * round(p * 30):<30} {p:5.0%}")

        likely = [platform for platform, p in now.items() if p >= 0.5]
        print("\nPlatforms you probably use:", ", ".join(likely) if likely else "none above 50%")
        print(f"Expected number of platforms: {now.sum():.1f} "
              f"(average adult: {self.all_adults.sum():.1f})")

        ratio = (now / self.all_adults).sort_values(ascending=False)
        higher = [f"{platform} ({ratio[platform]:.1f}x)" for platform in ratio.index[:3]
                  if ratio[platform] > 1.1]
        if higher:
            print("More used by your group than by the average adult:", ", ".join(higher))

        print("\nChange at your age, ANES 2020-22 vs Pew 2025:")
        for platform, p_before in before.items():
            change = (now[platform] - p_before) * 100
            print(f"  {platform:<13} {p_before:5.0%} -> {now[platform]:5.0%}  ({change:+.0f} points)")

        chosen = [goal] if goal in goals else list(goals)
        print("\nSuggested platforms (most used by people your age first):")
        for g in chosen:
            label, options = goals[g]
            best = sorted(options, key=lambda platform: now[platform], reverse=True)[:2]
            text = " or ".join(f"{platform} ({now[platform]:.0%})" for platform in best)
            print(f"  {label}: {text}")

        print("\nNote: these are averages for US adults in 2025 who said they ever use "
              "each platform,\nnot a prediction about one specific person.")

    def ask_user(self):
        print("\nPress Enter to skip the optional questions.")
        age = ask_age()
        gender = ask_option("Gender", list(gender_codes.values()))
        education = ask_option("Education", list(education_codes.values()))
        metro = ask_option("Area", list(metro_codes.values()))
        goal_names = list(goals)
        goal = ask_option("Main goal", goal_names, [goals[g][0] for g in goal_names])
        self.show(age, gender, education, metro, goal)


def ask_age():
    while True:
        answer = input("Your age: ").strip()
        if answer.isdigit() and 18 <= int(answer) <= 110:
            return int(answer)
        print("Please write a number between 18 and 110 (the surveys only include adults)")


def ask_option(question, options, labels=None):
    if labels is None:
        labels = options
    menu = "  ".join(f"{i}) {label}" for i, label in enumerate(labels, start=1))
    while True:
        answer = input(f"{question}? {menu}: ").strip()
        if answer == "":
            return None
        if answer.isdigit() and 1 <= int(answer) <= len(options):
            return options[int(answer) - 1]
        print(f"Write a number from 1 to {len(options)} or press Enter")


def evaluate():
    # test the models on 25% of Pew that was not used for training,
    # with only age and with age + gender, education and metro
    pew = load_pew()
    results = []
    for platform in pew_platforms.values():
        rows = pew.dropna(subset=[platform])
        train, test = train_test_split(rows, test_size=0.25, random_state=42,
                                       stratify=rows[platform])
        line = {"platform": platform, "% users": round(weighted_pct(rows, platform) * 100, 1)}
        for name, columns in [("AUC age only", []), ("AUC age + demographics", demographics)]:
            model = build_model(columns)
            model.fit(train[["age"] + columns], train[platform].astype(int),
                      logreg__sample_weight=train["weight"])
            probs = model.predict_proba(test[["age"] + columns])[:, 1]
            line[name] = round(roc_auc_score(test[platform], probs, sample_weight=test["weight"]), 3)
        results.append(line)
    return pd.DataFrame(results).set_index("platform")


def match_option(text, options):
    # lets the user write "woman" or "wo" instead of "Woman"
    if text is None:
        return None
    for option in options:
        if option.lower().startswith(text.lower()):
            return option
    raise SystemExit(f"'{text}' is not valid, use one of: {options}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--age", type=int)
    parser.add_argument("--gender")
    parser.add_argument("--education")
    parser.add_argument("--metro")
    parser.add_argument("--goal", choices=list(goals))
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()

    if args.evaluate:
        print(evaluate())
    else:
        advisor = Advisor()
        if args.age is None:
            try:
                advisor.ask_user()
            except (EOFError, KeyboardInterrupt):
                print("\nBye")
        else:
            advisor.show(args.age,
                         match_option(args.gender, list(gender_codes.values())),
                         match_option(args.education, list(education_codes.values())),
                         match_option(args.metro, list(metro_codes.values())),
                         args.goal)
