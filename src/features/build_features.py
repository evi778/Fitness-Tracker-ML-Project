import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from DataTransformation import LowPassFilter, PrincipalComponentAnalysis
from TemporalAbstraction import NumericalAbstraction
from FrequencyAbstraction import FourierTransformation
from sklearn.cluster import KMeans


df = pd.read_pickle("../../data/interim/02_outliers_removed_chauvenets.pkl")
coloumns = list(df.columns[:6])

plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (20, 10)
plt.rcParams["figure.dpi"] = 100
plt.rcParams["lines.linewidth"] = 2

for col in coloumns:
    df[col] = df[col].interpolate()

for s in df["set"].unique():
    start = df[df["set"] == s].index[-1]
    end = df[df["set"] == s].index[0]
    duration = (start - end).total_seconds()
    df.loc[df["set"] == s, "duration"] = duration


durr = df.groupby("category")["duration"].mean()

avg_heavy = durr.iloc[0] / 5
avg_medium = durr.iloc[1] / 10


df_lowpass = df.copy()
lowpass = LowPassFilter()

fc = 1000 / 200  # we store data for every 200 ms
c = 1.2

for col in coloumns:
    df_lowpass = lowpass.low_pass_filter(df_lowpass, col, fc, c)
    df_lowpass[col] = df_lowpass[col + "_lowpass"]
    del df_lowpass[col + "_lowpass"]


df_pca = df_lowpass.copy()
PCA = PrincipalComponentAnalysis()

subset = PCA.determine_pc_explained_variance(df_pca, coloumns)
# plt.plot(range(1, 7), subset) we need 3 variables to explain

df_pca = PCA.apply_pca(df_pca, coloumns, 3)


df_squared = df_pca.copy()
acc_r = df_squared["acc_x"] ** 2 + df_squared["acc_y"] ** 2 + df_squared["acc_z"] ** 2
gyr_r = df_squared["gyr_x"] ** 2 + df_squared["gyr_y"] ** 2 + df_squared["gyr_z"] ** 2

df_squared["acc_r"] = np.sqrt(acc_r)
df_squared["gyr_r"] = np.sqrt(gyr_r)


df_temp = df_squared.copy()

NumAbs = NumericalAbstraction()
coloumns = coloumns + ["acc_r", "gyr_r"]

df_temp_list = []

for s in df["set"].unique():
    subset = df_temp[df_temp["set"] == s].copy()
    for col in coloumns:
        NumAbs.abstract_numerical(subset, [col], 5, "mean")
        NumAbs.abstract_numerical(subset, [col], 5, "std")
    df_temp_list.append(subset)

df_temp = pd.concat(df_temp_list)


df_freq = df_temp.copy()
fs = int(1000 / 200)
ws = int(2800 / 200)

Freq = FourierTransformation()

df_freq_list = []

for s in df["set"].unique():
    subset = df_freq[df_freq["set"] == s].reset_index(drop=False).copy()
    Freq.abstract_frequency(subset, coloumns, ws, fs)
    df_freq_list.append(subset)

df_freq = pd.concat(df_freq_list).set_index("epoch (ms)", drop=True)

df_freq = df_freq.dropna()
df_freq = df_freq[::2]


cluster_coloums = ["acc_x", "acc_y", "acc_z"]
df_cluster = df_freq.copy()
inertias = []


for k in range(2, 10):
    subset = df_cluster[cluster_coloums]
    kmeans = KMeans(n_clusters=k, n_init=20, random_state=0)
    cluster_means = kmeans.fit_predict(subset)
    inertias.append(kmeans.inertia_)

""" 
plt.figure(figsize=(10,10))
plt.plot(range(2, 10), inertias)
plt.show()
"""


subset = df_cluster[cluster_coloums]
kmeans = KMeans(n_clusters=5, n_init=20, random_state=0)
cluster_means = kmeans.fit_predict(subset)
df_cluster["cluster"] = cluster_means
print(list(df_cluster.columns))

df_cluster.to_pickle("../../data/interim/03_data_features.pkl")
