from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nflreadpy as nfl
import numpy as np
import pandas as pd

START, END = 2009,2025
TRAIN_END, VAL_END = 2021,2023
RUN_TEST = True #flip this to true only when ready to test
LAMBDAS = [1e-4,1e-3,1e-2,1e-1] # L2 penalties

# all features used in the regression
FEATURES = [
    "ydstogo",
    "log_ydstogo",
    "is_one_yard",
    "yardline_100",
    "score_differential",
    "game_seconds_remaining",
    "is_home",
]

OUT = Path("fourth_down_output")
OUT.mkdir(exist_ok=True)

# columns we need from dataset
NEEDED = ["season","season_type","down","ydstogo","yardline_100", "game_seconds_remaining", "score_differential", "posteam", "home_team","fourth_down_converted", "fourth_down_failed", "qb_kneel", "qb_spike", "play_type"]
#turn the dataset's table to a pandas table for me
pbp = nfl.load_pbp(list(range(START, END + 1))).select(NEEDED).to_pandas()
#looking for only regular season and fourth down plays
d = pbp[(pbp["season_type"] == "REG")&(pbp["down"] == 4)]
# only want plays that ended in a conversion or a failed conversion (no punts or FGs)
d = d[(d["fourth_down_converted"] == 1) |(d["fourth_down_failed"] == 1)]
#remove kneels or spikes (thereshouldn't be many instances, but just in case)
d = d[(d["qb_kneel"].fillna(0) == 0)& (d["qb_spike"].fillna(0) == 0)]
d = d[d["play_type"].isin(["run","pass"])]
#drop any row that is missing a value for an attribute we need
d = d.dropna(subset=["ydstogo", "yardline_100", "game_seconds_remaining","score_differential", "posteam", "home_team"])
# build a dataframe
df = pd.DataFrame({
    "season": d["season"].values,
    # 1 if team converts, 0 else
    "converted": (d["fourth_down_converted"] == 1).astype(int).values,
    # all features we know before the snap
    "ydstogo": d["ydstogo"].values,
    "log_ydstogo": np.log(d["ydstogo"].clip(lower=1)).values,
    "is_one_yard": (d["ydstogo"] == 1).astype(int).values, #4th and 1 usually a different scenario (tush push)
    "yardline_100": d["yardline_100"].values,
    "score_differential": d["score_differential"].values, # offense leading is +, else -
    "game_seconds_remaining": d["game_seconds_remaining"].values,
    "is_home": (d["posteam"] == d["home_team"]).astype(int).values, #prob doesnt matter a ton but crowd noise can impact penalties
})
df.to_csv(OUT / "fourth_down_attempts.csv", index=False)

# split by season, print info about our data
train = df[df.season <= TRAIN_END]
val = df[(df.season > TRAIN_END) & (df.season <= VAL_END)]
test = df[df.season > VAL_END]
y_train = train.converted.values.astype(float)
y_val = val.converted.values.astype(float)
print("Attempts:", len(df))
print("Training:", len(train))
print("Validation:", len(val))
print("Test:", len(test))
print("Training conversion rate:", train.converted.mean())
print("Validation conversion rate:", val.converted.mean())
print("Test conversion rate:", test.converted.mean())

def sigmoid(x):
    return 1 / (1 +np.exp(-x))
# loss function, should be better to optimize prob predictions compared to 0-1 loss 
def log_loss(y, p):
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

# run SGD to fit
def fit(X,y,lam,lr=0.1,epochs=100,batch=32):
    rng = np.random.default_rng(10)
    w,b = np.zeros(X.shape[1]), 0.0
    for epoch in range(epochs):
        # decreas learning rate for later epochs
        step = lr / (1+0.05*epoch)
        #shuffle indices
        order = rng.permutation(len(X))
        for i in range(0,len(X), batch):
            # get current batch indices
            idx = order[i:i+batch]
            # calcilate pred error
            err = sigmoid(X[idx] @ w +b)-y[idx]
            # update weights (including regularizer)
            w -= step * (X[idx].T @ err / len(idx) + lam * w)
            b -= step * err.mean()
    return w, b

print("\nBase rate (predict the training conversion rate every time):")
print("validation log-loss:", log_loss(y_val, np.full(len(y_val), train.converted.mean())))

# INITIAL APPROACH (INTENTIONALLY COMMENTED OUT)

# FEATURE_SETS = {
#     "yards to go only": ["ydstogo"],
#     "log yards to go only": ["log_ydstogo"],
#     "yards to go + one-yard indicator": ["ydstogo", "is_one_yard"],
#     "yards to go + situational": ["ydstogo", "yardline_100", "score_differential", "game_seconds_remaining", "is_home"],
# }
#
# best = None
# for name, cols in FEATURE_SETS.items():
#     # standardize using train-only statistics to avoid peeking
#     mean, std = train[cols].mean(), train[cols].std()
#     X_train = ((train[cols] - mean) / std).values
#     X_val = ((val[cols] - mean) / std).values
#     for lam in LAMBDAS:
#         w, b = fit(X_train, y_train, lam)
#         p_train = sigmoid(X_train @ w + b)
#         p_val = sigmoid(X_val @ w + b)
#         train_loss = log_loss(y_train, p_train)
#         val_loss = log_loss(y_val, p_val)
#         print(name, lam, "train:", round(train_loss, 4), "val:", round(val_loss, 4))
#         # keep the model with the lowest validation loss
#         if best is None or val_loss < best["loss"]:
#             best = dict(loss=val_loss, name=name, cols=cols, lam=lam, w=w, p_val=p_val)

# FINAL APPRPOACH

# compare different L2 penalty strengths using all features
# keep the model with the lowest validation log-loss
best = None
# standardizing
# using train only statistics to avoid peeking
mean, std = train[FEATURES].mean(), train[FEATURES].std()
X_train = ((train[FEATURES] - mean) / std).values
X_val = ((val[FEATURES] - mean) / std).values

for lam in LAMBDAS:
    # train and validation loss for each lambda
    w, b = fit(X_train, y_train, lam)
    p_train = sigmoid(X_train @ w + b)
    p_val = sigmoid(X_val @ w + b)
    train_loss = log_loss(y_train, p_train)
    val_loss = log_loss(y_val, p_val)
    print("all features", lam, "train:", round(train_loss, 4), "val:", round(val_loss, 4))
    #updatr best if necessary
    if best is None or val_loss < best["loss"]:
        best = dict(loss=val_loss, name="all features", cols=FEATURES, lam=lam, w=w, p_val=p_val)

# lambda of the best model
print("best model:", best["name"], best["lam"])
# learned weights of the best model
print("weights:")
for feature, weight in zip(best["cols"], best["w"]):
    print(feature, round(weight, 4))

# compare the model's predicted conversion rate with the actual rate for each group of distances
pred = best["p_val"]
yards = val["ydstogo"].values
groups = [("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4-6", 4, 6), ("7-10", 7, 10), ("11+", 11, 100)]
print("group, plays, predicted, actual")
for label, low, high in groups:
    in_group = (yards >= low) & (yards <= high)
    n = in_group.sum()
    predicted = pred[in_group].mean()
    actual = y_val[in_group].mean()
    print(label, n, round(predicted, 3), round(actual, 3))
#max distance of 12
capped = np.minimum(yards, 12)
distances = list(range(1, 13))
actual_rates = []
predicted_rates = []
for dist in distances:
    in_group = capped == dist
    #get rates
    actual_rates.append(y_val[in_group].mean())
    predicted_rates.append(pred[in_group].mean())

plt.figure(figsize=(6, 4))
plt.plot(distances, actual_rates, "o-", label="Actual")
plt.plot(distances, predicted_rates, "s--", label="Model")
plt.xlabel("Yards to go (12 = 12 or more)")
plt.ylabel("Conversion rate")
plt.title("Validation: conversion rate by yards to go")
plt.legend()
(OUT / "figures").mkdir(exist_ok=True)
plt.savefig(OUT / "figures" / "by_yards_to_go.png", dpi=150, bbox_inches="tight")

if RUN_TEST:
    cols = best["cols"]
    # refit on train + validation with the best lambda
    dev = pd.concat([train, val])
    #standardizing
    mean, std = dev[cols].mean(), dev[cols].std()
    w, b = fit(((dev[cols] - mean) / std).values, dev.converted.values.astype(float), best["lam"])
    #test preds and labels
    p_test = sigmoid(((test[cols] - mean) / std).values @ w + b)
    y_test = test.converted.values.astype(float)
    print("test log-loss:", round(log_loss(y_test, p_test),4))
    print("base rate log-loss:", round(log_loss(y_test,np.full(len(y_test),dev.converted.mean())), 4))
    # model sanity check
    print("mean predicted:", round(p_test.mean(), 3), "actual:", round(y_test.mean(), 3))
    #compare predicted and actual conversion rates by distance on the test seasons
    #(reuses the distance groups and distances list defined above for validation)
    test_yards = test["ydstogo"].values
    print("test group, plays, predicted, actual")
    for label, low, high in groups:
        in_group = (test_yards >= low) & (test_yards <= high)
        print(label, in_group.sum(), round(p_test[in_group].mean(), 3), round(y_test[in_group].mean(), 3))

    # same plot as the validation figure, using test predictions (12 = 12 or more)
    test_capped = np.minimum(test_yards, 12)
    test_actual = []
    test_predicted = []
    for dist in distances:
        in_group = test_capped == dist
        test_actual.append(y_test[in_group].mean())
        test_predicted.append(p_test[in_group].mean())

    plt.figure(figsize=(6, 4))
    plt.plot(distances, test_actual, "o-", label="Actual")
    plt.plot(distances, test_predicted, "s--", label="Model")
    plt.xlabel("Yards to go (12 = 12 or more)")
    plt.ylabel("Conversion rate")
    plt.title("Test: conversion rate by yards to go")
    plt.legend()
    plt.savefig(OUT / "figures" / "by_yards_to_go_test.png", dpi=150, bbox_inches="tight")