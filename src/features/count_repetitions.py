import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from DataTransformation import LowPassFilter
from scipy.signal import argrelextrema
from sklearn.metrics import mean_absolute_error

pd.options.mode.chained_assignment = None


# Plot settings
plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (20, 5)
plt.rcParams["figure.dpi"] = 100
plt.rcParams["lines.linewidth"] = 2


df = pd.read_pickle("../../data/interim/01_data_processed.pkl")
df = df[df["label"] != "rest"]

acc_r = df["acc_x"] ** 2 + df["acc_y"] ** 2 + df["acc_z"] ** 2
gyr_r = df["gyr_x"] ** 2 + df["gyr_y"] ** 2 + df["gyr_z"] ** 2
df["acc_r"] = np.sqrt(acc_r)
df["gyr_r"] = np.sqrt(gyr_r)


bench_df = df[df["label"] == "bench"]
ohp_df = df[df["label"] == "ohp"]
squat_df = df[df["label"] == "squat"]
deadlift_df = df[df["label"] == "dead"]
row_df = df[df["label"] == "row"]

bench_set = bench_df[bench_df["set"] == bench_df["set"].unique()[0]]
ohp_set = ohp_df[ohp_df["set"] == ohp_df["set"].unique()[0]]
deadlift_set = deadlift_df[deadlift_df["set"] == deadlift_df["set"].unique()[0]]
squat_set = squat_df[squat_df["set"] == squat_df["set"].unique()[0]]
row_set = row_df[row_df["set"] == row_df["set"].unique()[0]]


LowPass = LowPassFilter()
fs = 1000 / 200


def count_repetitions(data_set, column="acc_r", fs=fs, cutoff=0.4, order=10):
    data = LowPass.low_pass_filter(
        data_table=data_set,
        col=column,
        sampling_frequency=fs,
        cutoff_frequency=cutoff,
        order=order,
    )

    reps = argrelextrema(data[column + "_lowpass"].values, np.greater)
    peaks = data.iloc[reps]

    fig, ax = plt.subplots()
    plt.plot(data_set[f"{column}_lowpass"])
    plt.plot(peaks[f"{column}_lowpass"], "o", color="red")
    ax.set_ylabel(f"{column}_lowpass")
    excercise = data_set["label"].iloc[0].title()
    category = data_set["category"].iloc[0].title()
    plt.title(f"{excercise} - {category} - Repetitions: {len(peaks)}")
    plt.show()

    return len(peaks)


# print(count_repetitions(bench_set))
# print(count_repetitions(ohp_set))
# print(count_repetitions(deadlift_set))
# print(count_repetitions(squat_set))
# print(count_repetitions(row_set))

df["repetitions"] = df["category"].apply(lambda x: 5 if x == "heavy" else 10)
rep_df = df.groupby(["set", "label", "category"]).max().reset_index()
rep_df = rep_df[["set", "label", "category", "repetitions"]]
rep_df["predicted_repetitions"] = 0

for s in rep_df["set"].unique():
    subset = df[df["set"] == s]

    column = "acc_r"

    if subset["label"].iloc[0] == "bench":
        cutoff = 0.43
        if subset["category"].iloc[0] == "medium":
            cutoff = 0.45

    if subset["label"].iloc[0] == "dead":
        cutoff = 0.4
        if subset["category"].iloc[0] == "medium":
            cutoff = 0.35

    if subset["label"].iloc[0] == "squat":
        cutoff = 0.35
        if subset["category"].iloc[0] == "medium":
            cutoff = 0.55

    if subset["label"].iloc[0] == "row":
        cutoff = 0.65
        column = "gyr_x"
        if subset["category"].iloc[0] == "medium":
            cutoff = 0.61

    if subset["label"].iloc[0] == "ohp":
        cutoff = 0.39
        if subset["category"].iloc[0] == "medium":
            cutoff = 0.64

    reps = count_repetitions(subset, column=column, cutoff=cutoff)
    rep_df.loc[rep_df["set"] == s, "predicted_repetitions"] = reps

error = mean_absolute_error(
    rep_df["repetitions"], rep_df["predicted_repetitions"]
).__round__(2)
print(error)

rep_df.groupby(["label", "category"])[
    ["repetitions", "predicted_repetitions"]
].mean().plot.bar()
