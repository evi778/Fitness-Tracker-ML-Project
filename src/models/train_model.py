import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from LearningAlgorithms import ClassificationAlgorithms
import seaborn as sns
import itertools
from sklearn.metrics import accuracy_score, confusion_matrix


# Plot settings
plt.style.use("fivethirtyeight")
plt.rcParams["figure.figsize"] = (20, 5)
plt.rcParams["figure.dpi"] = 100
plt.rcParams["lines.linewidth"] = 2


df = pd.read_pickle("../../data/interim/03_data_features.pkl")


df_train = df.drop(["participant", "set", "duration"], axis=1)
X = df_train.drop("label", axis=1)
y = df_train["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train = X_train.select_dtypes(include=[np.number])
X_test = X_test.select_dtypes(include=[np.number])

basic_features = list(["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"])
square_features = list(["acc_r", "gyr_r"])
pca_features = list(["pca_1", "pca_2", "pca_3"])
time_features = list(f for f in df_train.columns if "_temp_" in f)
freq_features = list(f for f in df_train.columns if ("_freq" in f) or ("_pse" in f))
cluster_feature = ["cluster"]

# print("Basic features:", len(basic_features))
# print("Square features:", len(square_features))
# print("PCA features:", len(pca_features))
# print("Time features:", len(time_features))
# print("Frequency features:", len(freq_features))
# print("Cluster feature:", len(cluster_feature))

feature_set1 = list(set(basic_features))
feature_set2 = list(set(basic_features + square_features + pca_features))
feature_set3 = list(set(feature_set2 + time_features))
feature_set4 = list(set(feature_set3 + freq_features + cluster_feature))

learner = ClassificationAlgorithms()
max_features = 10

# selected_features, ordered_features, ordered_scores = learner.forward_selection(
#     max_features, X_train, y_train
# )
# print("Selected features:", selected_features)

selected_features = [
    "pca_1",
    "acc_x_freq_0.0_Hz_ws_14",
    "acc_z_freq_0.0_Hz_ws_14",
    "gyr_r_freq_0.0_Hz_ws_14",
    "acc_r_temp_std_ws_5",
    "acc_y_max_freq",
    "gyr_x_pse",
    "gyr_y_pse",
    "acc_y_temp_mean_ws_5",
    "gyr_r_temp_mean_ws_5",
]

possible_feature_sets = [
    feature_set1,
    feature_set2,
    feature_set3,
    feature_set4,
    selected_features,
]

feature_names = [
    "Feature Set 1",
    "Feature Set 2",
    "Feature Set 3",
    "Feature Set 4",
    "Selected Features",
]

iterations = 1
score_df = pd.DataFrame()

for i, f in zip(range(len(possible_feature_sets)), feature_names):
    print("Feature set:", i)
    selected_train_X = X_train[possible_feature_sets[i]]
    selected_test_X = X_test[possible_feature_sets[i]]

    # First run non deterministic classifiers to average their score.
    performance_test_nn = 0
    performance_test_rf = 0

    for it in range(0, iterations):
        print("\tTraining neural network,", it)
        (
            class_train_y,
            class_test_y,
            class_train_prob_y,
            class_test_prob_y,
        ) = learner.feedforward_neural_network(
            selected_train_X,
            y_train,
            selected_test_X,
            gridsearch=False,
        )
        performance_test_nn += accuracy_score(y_test, class_test_y)

        print("\tTraining random forest,", it)
        (
            class_train_y,
            class_test_y,
            class_train_prob_y,
            class_test_prob_y,
        ) = learner.random_forest(
            selected_train_X, y_train, selected_test_X, gridsearch=True
        )
        performance_test_rf += accuracy_score(y_test, class_test_y)

    performance_test_nn = performance_test_nn / iterations
    performance_test_rf = performance_test_rf / iterations

    # And we run our deterministic classifiers:
    print("\tTraining KNN")
    (
        class_train_y,
        class_test_y,
        class_train_prob_y,
        class_test_prob_y,
    ) = learner.k_nearest_neighbor(
        selected_train_X, y_train, selected_test_X, gridsearch=True
    )
    performance_test_knn = accuracy_score(y_test, class_test_y)

    print("\tTraining decision tree")
    (
        class_train_y,
        class_test_y,
        class_train_prob_y,
        class_test_prob_y,
    ) = learner.decision_tree(
        selected_train_X, y_train, selected_test_X, gridsearch=True
    )
    performance_test_dt = accuracy_score(y_test, class_test_y)

    print("\tTraining naive bayes")
    (
        class_train_y,
        class_test_y,
        class_train_prob_y,
        class_test_prob_y,
    ) = learner.naive_bayes(selected_train_X, y_train, selected_test_X)

    performance_test_nb = accuracy_score(y_test, class_test_y)

    # Save results to dataframe
    models = ["NN", "RF", "KNN", "DT", "NB"]
    new_scores = pd.DataFrame(
        {
            "model": models,
            "feature_set": f,
            "accuracy": [
                performance_test_nn,
                performance_test_rf,
                performance_test_knn,
                performance_test_dt,
                performance_test_nb,
            ],
        }
    )
    score_df = pd.concat([score_df, new_scores])

plt.figure(figsize=(10, 20))
sns.barplot(
    data=score_df,
    y="accuracy",
    hue="feature_set",
    x="model",
)
plt.ylim(0.7, 1)
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.legend(loc="lower right")
plt.show()


# Test on participant A
participend_df = df.drop(["set", "duration"], axis=1)

X_train = participend_df[participend_df["participant"] != "A"].drop("label", axis=1)
X_train = X_train.drop("participant", axis=1)
X_test = participend_df[participend_df["participant"] == "A"].drop("label", axis=1)
X_test = X_test.drop("participant", axis=1)

y_train = participend_df[participend_df["participant"] != "A"]["label"]
y_test = participend_df[participend_df["participant"] == "A"]["label"]


(
    class_train_y,
    class_test_y,
    class_train_prob_y,
    class_test_prob_y,
) = learner.feedforward_neural_network(
    X_train[feature_set4],
    y_train,
    X_test[feature_set4],
    gridsearch=True,
)

accuracy_score = accuracy_score(y_test, class_test_y)
classes = class_test_prob_y.columns
cm = confusion_matrix(y_test, class_test_y, labels=classes)

# create confusion matrix for cm
plt.figure(figsize=(10, 10))
plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
plt.title("Confusion matrix")
plt.colorbar()
tick_marks = np.arange(len(classes))
plt.xticks(tick_marks, classes, rotation=45)
plt.yticks(tick_marks, classes)

thresh = cm.max() / 2.0
for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
    plt.text(
        j,
        i,
        format(cm[i, j]),
        horizontalalignment="center",
        color="white" if cm[i, j] > thresh else "black",
    )
plt.ylabel("True label")
plt.xlabel("Predicted label")
plt.grid(False)
plt.show()

print("Accuracy on participant A:", accuracy_score)
