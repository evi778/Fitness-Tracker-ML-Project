import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl


data = pd.read_pickle("../../data/interim/01_data_processed.pkl")


mpl.style.use("seaborn-v0_8-deep")
mpl.rcParams["figure.figsize"] = (20, 5)
mpl.rcParams["figure.dpi"] = 100

labels = data["label"].unique()
participants = data["participant"].unique()
# print(labels)
# print(participants)

for label in labels:
    for participant in participants:
        subset = data[
            (data["label"] == label) & (data["participant"] == participant)
        ].reset_index(drop=True)
        if subset.empty:
            continue

        fig, ax = plt.subplots(nrows=2, sharex=True, figsize=(20, 10))

        subset[["acc_x", "acc_y", "acc_z"]].plot(ax=ax[0])
        subset[["gyr_x", "gyr_y", "gyr_z"]].plot(ax=ax[1])

        # ax[0].set_title(f"Accelerometer Data - Label: {label}, Participant: {participant}")
        # ax[1].set_title(f"Gyrometar Data - Label: {label}, Participant: {participant}")
        ax[0].legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.15),
            ncol=3,
            fancybox=True,
            shadow=True,
        )
        ax[1].legend(
            loc="upper center",
            bbox_to_anchor=(0.5, 1.15),
            ncol=3,
            fancybox=True,
            shadow=True,
        )
        ax[1].set_xlabel("Samples")

        plt.savefig(f"../../reports/figures/{label.title()} ({participant}).png")
        plt.show()
