#This is the import mashing code list. It will take pretty much zero time but it is the most imporatant file. Just copy and paste into terminal. Then, click enter.
#Also, when you run the code, it should say 1:1. If it doesn't, then something went wrong. It works on my computer so it must be that there is a OS or python version issue, probably the former.
#You MUST run these in order and ONLY one time! It might brick your computer if you mess it up too many times.

import shutil, time, zipfile
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from scipy import stats
from scipy.special import logsumexp
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.tree import DecisionTreeRegressor, plot_tree
from stochtree import BARTModel
ROOT = Path.cwd()
DATA, RAW = ROOT / "data", ROOT / "data" / "raw"
FIGURES, RESULTS = ROOT / "figures", ROOT / "results"
_ = [d.mkdir(parents=True, exist_ok=True) for d in (RAW, FIGURES, RESULTS)]
BLUE, GRAY, LIGHT, INK = "#257de0", "#9c9c9c", "#c9d9ee", "#1f1f1f"
TEAM_STATE = {4: ("Arizona", "ARI", 2011), 8: ("Colorado", "DEN", 2011),
              13: ("Georgia", "ATL", 2011), 18: ("Indiana", "IND", 2011),
              22: ("Louisiana", "NO", 2011), 25: ("Massachusetts", "NE", 2011),
              26: ("Michigan", "DET", 2011), 27: ("Minnesota", "MIN", 2011),
              37: ("North Carolina", "CAR", 2011), 47: ("Tennessee", "TEN", 2011),
              53: ("Washington", "SEA", 2011), 55: ("Wisconsin", "GB", 2011),
              29: ("Missouri", "KC", 2016), 32: ("Nevada", "LV", 2020)}
#DO NOT TOUCH. All charts will fail if CONTROLS is messed up.
CONTROLS = ["sex", "age_group", "education", "income", "employment", "race",
            "marital", "exercise", "smoker", "fips", "month", "season"]
LABELS = {"sex": "Sex", "age_group": "Age group", "education": "Education",
          "income": "Income group", "employment": "Employment", "race": "Race",
          "marital": "Marital status", "exercise": "Exercise", "smoker": "Smoking",
          "fips": "State", "month": "Month", "season": "Season",
          "games30": "Games in window", "favored30": "Games favored",
          "upsets30": "Upset losses", "upsets30_shuffled": "Upset losses, shuffled"}
CFG = dict(prior_draws=40000, prior_iter=40000, restarts=10, sim_iter=20000,
           bc_n=5000, bc_iter=30000, bc_burn=10000, bc_thin=10, bc_bart_mcmc=500,
           bart_trees=100, bart_burn=50, bart_keep=250, delta_rows=20000,
           perm_trees=20, perm_keep=150, perm_rows=10000, sims=19)
def style(ax):
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(BLACK)
    ax.tick_params(labelsize=8, colors="#444444")
def write_macros(path, macros):
    lines = ["\\renewcommand{\\" + k + "}{" + str(v) + "}" for k, v in macros.items()]
    path.write_text("\n".join(lines) + "\n")
print("1:1")