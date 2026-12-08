import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from animal_re_id.models import EncounterPredictions


def get_accuracies(predictions: dict[str, EncounterPredictions], identities: dict[str, str], n_encounters: int, ks: list[int]) -> list[dict]:
    accuracies = []
    for matching_part, prediction in predictions.items():
        for k in ks:
            accuracy = prediction.compute_matches(k, identities) / n_encounters
            accuracies.append({"matching_part": matching_part, "k": k, "accuracy": accuracy})
    return accuracies


def get_matches(predictions: dict[str, EncounterPredictions], identities: dict[str, str], n_encounters: int, ks: list[int]) -> list[dict]:
    # Number of correctly identified query encounters, accuracies are computed only after summing over splits
    matches = []
    for matching_part, prediction in predictions.items():
        for k in ks:
            correct = prediction.compute_matches(k, identities)
            matches.append({"matching_part": matching_part, "k": k, "correct": correct, "n_encounters": n_encounters})
    return matches


def get_accuracy_table(matches: pd.DataFrame, k: int, matching_parts: list[str]) -> pd.DataFrame:
    # Accuracy over all query encounters of all splits, every encounter has the same weight
    matches_k = matches[matches["k"] == k]
    sums = matches_k.groupby(["B", "name", "matching_part"])[["correct", "n_encounters"]].sum()
    accuracy = sums["correct"] / sums["n_encounters"]
    table = accuracy.unstack("matching_part")
    return table[matching_parts]


def get_info(dataset, splitters):
    identities = {}
    for encounter_id, df_encounter in dataset.metadata.groupby("encounter_id"):
        identity = df_encounter["identity"].unique().tolist()
        if len(identity) != 1:
            raise ValueError("Multiple identities for encounter")
        identities[encounter_id] = identity[0]

    n_encounters = {}
    for splitter in splitters:
        split = splitter.get_split(dataset.metadata)
        n_encounters[split.name] = dataset.metadata.loc[split.mask_query, "encounter_id"].nunique()

    return identities, n_encounters


def plot_best_scores(best_scores, matching_parts, y_max=None, use_title=True):
    best_scores_arr = np.asarray(best_scores, dtype=object)

    plt.figure(figsize=(12, 2))
    for i, m in enumerate(matching_parts):
        for correct, color in zip([True, False], ["green", "red"]):
            mask1 = best_scores_arr[:, 0] == correct
            mask2 = best_scores_arr[:, 2] == m
            mask = mask1 & mask2

            plt.subplot(1, len(matching_parts), i + 1)
            plt.hist(best_scores_arr[mask, 1], alpha=0.6, color=color)
            if y_max is not None:
                plt.ylim([0, y_max])
            if use_title:
                plt.title(m)
            plt.grid(alpha=0.6)


def plot_accuracy_B(accuracy, matching_parts, figsize=None, ylim=None, ylabel=None):
    # TODO: handle the colors properly
    colors = ["green", "red", "blue", "orange", "purple"]
    ylim = [0, 1] if ylim is None else ylim

    plt.figure(figsize=figsize)
    for i, matching_part in enumerate(matching_parts + ["merged"]):
        plt.subplot(1, len(matching_parts) + 1, i + 1)
        for name, row in accuracy.loc[matching_part].iterrows():
            linestyle = "-" if "-" in name else "--"
            row = row.dropna()
            if len(row) == 1:
                # Methods computed for one B only (such as the priority) do not depend on B
                plt.axhline(row.iloc[0], linestyle=linestyle, color=colors[i], label=name)
            else:
                plt.plot(row.index, row.values, linestyle, color=colors[i], label=name)
        # plt.legend()
        plt.title(matching_part)
        plt.grid(alpha=0.7)
        plt.xlabel("B")
        plt.ylim(ylim)
        if i == 0 and ylabel is not None:
            plt.ylabel(ylabel)
