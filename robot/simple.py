"""The simple method to compare with: no memory and no neural network, only averages over the last second and a linear rule (logistic regression)."""
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from feel import examples

SECOND = 50


def averages(heard, t):
    """45 numbers that an engineer would look at: how far every joint is from its order, how fast it moves, tilt, turning, order."""
    part = heard[:, t - SECOND + 1:t + 1]
    miss = part[..., 6:18] - part[..., 30:42]
    return np.concatenate([np.abs(miss).mean(1), miss.mean(1), np.abs(part[..., 18:30]).mean(1), part[..., :3].mean(1), np.abs(part[..., 3:6]).mean(1), part[..., 42:45].mean(1)], 1)


def learn(walker, robots=6000, seed=900):
    """It gets the easier start: its examples look exactly like the exam (walk, something breaks, walk on or back up)."""
    x, y = [], []
    for k, plan in enumerate(("walk", "back")):
        heard, truth, *_ = examples(walker, robots, seed + k, seconds=5.6, plan=plan)
        for t in (70, 149, 200, 275):
            x.append(averages(heard, t)), y.append(truth[:, t])
    rule = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=.3))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rule.fit(np.concatenate(x), np.concatenate(y))


def chances(rule, heard, t, answers):
    """The chance of every answer, in the same order as the networks give it."""
    out = np.zeros((len(heard), answers))
    out[:, rule.classes_] = rule.predict_proba(averages(heard, t))
    return out
