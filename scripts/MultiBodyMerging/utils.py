from abc import ABC, abstractmethod
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from wildlife_datasets.datasets import WildlifeDataset

from animal_re_id.datasets import SeaTurtleID2022, StripeSpotter, combine_datasets_twe_from_paths
from animal_re_id.models import Calibration, EncounterPredictions, IdentityCalibration, WeightedCalibration, merge_data
from animal_re_id.similarity import SimilarityCache, SimilarityRunSpec


@dataclass
class Similarities:
    priority: np.ndarray
    matcher: np.ndarray
    query: WildlifeDataset
    database: WildlifeDataset


class Method(ABC):
    # Selects which similarity is used, the calibration merges the matching parts
    def __init__(self, name: str, calibration: Calibration) -> None:
        self.name = name
        self.calibration = calibration

    def get_Bs(self, Bs: list[int]) -> list[int]:
        return list(Bs)

    def get_B_merged(self, matching_part: str, B: int | None) -> int | None:
        # Budget which the merged prediction spends on matching_part
        return B

    @abstractmethod
    def get_similarity(self, similarity: Similarities, B: int | None, B_max: int | None) -> np.ndarray:
        raise NotImplementedError


class PriorityMethod(Method):
    def get_Bs(self, Bs: list[int]) -> list[int]:
        # The priority does not use the matcher, so it is computed only for B=0
        return [0]

    def get_similarity(self, similarity: Similarities, B: int | None, B_max: int | None) -> np.ndarray:
        return similarity.priority


class MatcherMethod(Method):
    # The matcher restricted to the top B priority pairs of every query image
    def get_similarity(self, similarity: Similarities, B: int | None, B_max: int | None) -> np.ndarray:
        if B >= B_max:
            return similarity.matcher
        return restrict_similarity_by_B(similarity.priority, similarity.matcher, B)


class BudgetMethod(Method):
    # B is the number of matcher evaluations per query encounter, not per query image.
    # Single parts spend the whole B on their own pairs, merged splits B among the parts by shares.
    def __init__(self, name: str, calibration: Calibration, shares: dict[str, float]) -> None:
        super().__init__(name, calibration)
        self.shares = shares

    def get_B_merged(self, matching_part: str, B: int | None) -> int | None:
        # The part with the largest share gets what is left after rounding
        matching_part_main = max(self.shares, key=self.shares.get)
        if matching_part != matching_part_main:
            return round(self.shares[matching_part] * B)
        B_others = sum(round(share * B) for other, share in self.shares.items() if other != matching_part_main)
        return B - B_others

    def get_similarity(self, similarity: Similarities, B: int | None, B_max: int | None) -> np.ndarray:
        encounters = similarity.query.metadata["encounter_id"].to_numpy()
        return restrict_similarity_per_encounter(similarity.priority, similarity.matcher, encounters, B)


@dataclass
class DatasetSetup:
    dataset_true: WildlifeDataset
    name_priority: str
    name_matcher: str
    methods: list[Method]
    matching_part_base: str
    y_max1: int
    y_max2: int


def get_dataset_setup(dataset_name: str, paths: dict, matching_parts: list[str]) -> DatasetSetup:
    if dataset_name == "TurtlewatchEgypt":
        dataset_true = combine_datasets_twe_from_paths(paths, load_segmentation=False)
        mask1 = dataset_true.metadata["identity"] != "unknown"
        mask2 = ~dataset_true.metadata["identity"].isnull()
        dataset_true = dataset_true.get_subset(mask1 & mask2)
        dataset_true.metadata["year"] = dataset_true.metadata["path"].str[:4].astype(int)
        return DatasetSetup(
            dataset_true=dataset_true,
            name_priority="miew",
            name_matcher="miew-aliked",
            methods=[
                PriorityMethod("miew", IdentityCalibration(matching_parts)),
                MatcherMethod("miew-aliked", WeightedCalibration(matching_parts, {"heads": 1.25})),
                BudgetMethod("miew-aliked-budget", WeightedCalibration(matching_parts, {"heads": 1.25}), {"heads": 0.7, "bodies": 0.1, "front flippers": 0.1, "hind flippers": 0.1}),
            ],
            matching_part_base="heads",
            y_max1=150,
            y_max2=350,
        )
    elif dataset_name == "SeaTurtleID2022":
        dataset_true = SeaTurtleID2022.from_paths(paths).wildlife_dataset
        return DatasetSetup(
            dataset_true=dataset_true,
            name_priority="dino",
            name_matcher="dino-aliked",
            methods=[
                PriorityMethod("dino", IdentityCalibration(matching_parts)),
                MatcherMethod("dino-aliked", IdentityCalibration(matching_parts)),
                BudgetMethod("dino-aliked-budget", IdentityCalibration(matching_parts), {"heads": 0.7, "bodies": 0.1, "front flippers": 0.1, "hind flippers": 0.1}),
            ],
            matching_part_base="heads",
            y_max1=60,
            y_max2=300,
        )
    elif dataset_name == "StripeSpotter":
        dataset_true = StripeSpotter.from_paths(paths).wildlife_dataset
        dataset_true = dataset_true.get_subset(range(int(len(dataset_true) / 2)))
        return DatasetSetup(
            dataset_true=dataset_true,
            name_priority="dino",
            name_matcher="dino-aliked",
            methods=[
                PriorityMethod("dino", IdentityCalibration(matching_parts)),
                MatcherMethod("dino-aliked", IdentityCalibration(matching_parts)),
                BudgetMethod("dino-aliked-budget", IdentityCalibration(matching_parts), {"flanks": 0.9, "bodies": 0.1}),
            ],
            matching_part_base="flanks",
            y_max1=60,
            y_max2=300,
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def load_similarities(
    run_specs: list[SimilarityRunSpec],
    cache: SimilarityCache,
    setup: DatasetSetup,
    policy_key: bool | None,
    split_name: str,
    matching_part: str,
) -> Similarities:
    run_specs_by_key = {(rs.pipeline_spec.name, rs.ignore_policy.cache_key, rs.splitter.get_split_name(), rs.matching_part): rs for rs in run_specs}
    saved_vars_priority = run_specs_by_key[(setup.name_priority, policy_key, split_name, matching_part)].load(cache)
    saved_vars_matcher = run_specs_by_key[(setup.name_matcher, policy_key, split_name, matching_part)].load(cache)
    return Similarities(
        priority=saved_vars_priority["similarity"],
        matcher=saved_vars_matcher["similarity"],
        query=saved_vars_matcher["query"],
        database=saved_vars_matcher["database"],
    )


def restrict_similarity_by_B(similarity_priority: np.ndarray, similarity_matcher: np.ndarray, B: int) -> np.ndarray:
    n_rows, n_cols = similarity_priority.shape
    B = min(B, n_cols)
    top_idx = np.argpartition(-similarity_priority, B - 1, axis=1)[:, :B]

    mask = np.ones_like(similarity_matcher, dtype=bool)
    rows = np.arange(n_rows)[:, None]
    mask[rows, top_idx] = False

    similarity = similarity_matcher.copy()
    similarity[mask] = -np.inf
    return similarity


def restrict_similarity_per_encounter(similarity_priority: np.ndarray, similarity_matcher: np.ndarray, encounters: np.ndarray, B: int) -> np.ndarray:
    # Keep the matcher score only for the B pairs of every query encounter with the highest priority.
    # Rows are query images, encounters[i] is the encounter of query image i.
    similarity = np.full_like(similarity_matcher, -np.inf)
    rows_by_encounter = pd.Series(encounters).groupby(encounters).indices
    for rows in rows_by_encounter.values():
        # The matcher was computed only for some pairs, only these can be selected
        row, column = np.nonzero(np.isfinite(similarity_matcher[rows]))
        scores = similarity_priority[rows[row], column]
        best = np.argsort(-scores, kind="stable")[:B]
        rows_best = rows[row[best]]
        columns_best = column[best]
        similarity[rows_best, columns_best] = similarity_matcher[rows_best, columns_best]
    return similarity


def get_predictions(
    similarities: dict[str, Similarities],
    method: Method,
    k_max: int,
    B: int | None = None,
    B_max: int | None = None,
) -> dict[str, EncounterPredictions]:
    predictions = {}
    predictions_merged = []
    for matching_part, similarity in similarities.items():
        similarity_used = method.get_similarity(similarity, B, B_max)
        prediction = EncounterPredictions.classify(similarity_used, similarity.query, similarity.database, matching_part, method.name, k_max)
        predictions[matching_part] = prediction

        # Merged may spend a different budget on every part
        B_merged = method.get_B_merged(matching_part, B)
        if B_merged != B:
            similarity_used = method.get_similarity(similarity, B_merged, B_max)
            prediction = EncounterPredictions.classify(similarity_used, similarity.query, similarity.database, matching_part, method.name, k_max)
        predictions_merged.append(prediction)
    predictions["merged"] = merge_data(predictions_merged, method.calibration)
    return predictions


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
