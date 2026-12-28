from dataclasses import dataclass

from pair_selectors import FittedSharesSelector, PooledSelector, Selector, SharesSelector, Similarities
from wildlife_datasets.datasets import WildlifeDataset

from animal_re_id.datasets import Melops, SeaTurtleID2022, StripeSpotter, combine_datasets_twe_from_paths
from animal_re_id.models import IdentityCalibration, IsotonicCalibration, IsotonicMeanCalibration, LogisticCalibration
from animal_re_id.similarity import SimilarityCache, SimilarityRunSpec


@dataclass
class DatasetSetup:
    dataset_true: WildlifeDataset
    name_priority: str
    name_matcher: str
    selectors: list[Selector]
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
            # Every part alone spends the whole budget, merged splits it among the parts by shares
            selectors=[SharesSelector(matching_part, IdentityCalibration([matching_part]), {matching_part: 1.0}) for matching_part in matching_parts]
            + [
                SharesSelector("merged 85/5", IdentityCalibration(matching_parts), {"bodies": 0.05, "heads": 0.85, "front flippers": 0.05, "hind flippers": 0.05}),
                SharesSelector("merged 70/10", IdentityCalibration(matching_parts), {"bodies": 0.1, "heads": 0.7, "front flippers": 0.1, "hind flippers": 0.1}),
                FittedSharesSelector("merged 70/10 isotonic mean", IsotonicMeanCalibration(matching_parts), {"bodies": 0.1, "heads": 0.7, "front flippers": 0.1, "hind flippers": 0.1}),
                FittedSharesSelector("merged 70/10 logistic", LogisticCalibration(matching_parts), {"bodies": 0.1, "heads": 0.7, "front flippers": 0.1, "hind flippers": 0.1}),
                SharesSelector("merged 25/25", IdentityCalibration(matching_parts), {"bodies": 0.25, "heads": 0.25, "front flippers": 0.25, "hind flippers": 0.25}),
                PooledSelector("pooled", IdentityCalibration(matching_parts), IdentityCalibration(matching_parts)),
                PooledSelector("pooled isotonic", IdentityCalibration(matching_parts), IsotonicCalibration(matching_parts)),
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
            # Every part alone spends the whole budget, merged splits it among the parts by shares
            selectors=[SharesSelector(matching_part, IdentityCalibration([matching_part]), {matching_part: 1.0}) for matching_part in matching_parts]
            + [
                SharesSelector("merged 85/5", IdentityCalibration(matching_parts), {"bodies": 0.05, "heads": 0.85, "front flippers": 0.05, "hind flippers": 0.05}),
                SharesSelector("merged 70/10", IdentityCalibration(matching_parts), {"bodies": 0.1, "heads": 0.7, "front flippers": 0.1, "hind flippers": 0.1}),
                FittedSharesSelector("merged 70/10 isotonic mean", IsotonicMeanCalibration(matching_parts), {"bodies": 0.1, "heads": 0.7, "front flippers": 0.1, "hind flippers": 0.1}),
                FittedSharesSelector("merged 70/10 logistic", LogisticCalibration(matching_parts), {"bodies": 0.1, "heads": 0.7, "front flippers": 0.1, "hind flippers": 0.1}),
                SharesSelector("merged 25/25", IdentityCalibration(matching_parts), {"bodies": 0.25, "heads": 0.25, "front flippers": 0.25, "hind flippers": 0.25}),
                PooledSelector("pooled", IdentityCalibration(matching_parts), IdentityCalibration(matching_parts)),
                PooledSelector("pooled isotonic", IdentityCalibration(matching_parts), IsotonicCalibration(matching_parts)),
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
            # Every part alone spends the whole budget, merged splits it among the parts by shares
            selectors=[SharesSelector(matching_part, IdentityCalibration([matching_part]), {matching_part: 1.0}) for matching_part in matching_parts]
            + [
                SharesSelector("merged 90/10", IdentityCalibration(matching_parts), {"bodies": 0.1, "flanks": 0.9}),
                SharesSelector("merged 80/20", IdentityCalibration(matching_parts), {"bodies": 0.2, "flanks": 0.8}),
                SharesSelector("merged 50/50", IdentityCalibration(matching_parts), {"bodies": 0.5, "flanks": 0.5}),
                PooledSelector("pooled", IdentityCalibration(matching_parts), IdentityCalibration(matching_parts)),
                PooledSelector("pooled isotonic", IdentityCalibration(matching_parts), IsotonicCalibration(matching_parts)),
            ],
            matching_part_base="flanks",
            y_max1=60,
            y_max2=300,
        )
    elif dataset_name == "Melops":
        dataset_true = Melops.from_paths(paths).wildlife_dataset
        return DatasetSetup(
            dataset_true=dataset_true,
            name_priority="miew",
            name_matcher="miew-aliked",
            # Every part alone spends the whole budget, merged splits it among the parts by shares
            selectors=[SharesSelector(matching_part, IdentityCalibration([matching_part]), {matching_part: 1.0}) for matching_part in matching_parts]
            + [
                SharesSelector("merged 70/30", IdentityCalibration(matching_parts), {"heads": 0.7, "headless": 0.3}),
                FittedSharesSelector("merged 70/30 isotonic mean", IsotonicMeanCalibration(matching_parts), {"heads": 0.7, "headless": 0.3}),
                FittedSharesSelector("merged 70/30 logistic", LogisticCalibration(matching_parts), {"heads": 0.7, "headless": 0.3}),
                SharesSelector("merged 50/50", IdentityCalibration(matching_parts), {"heads": 0.5, "headless": 0.5}),
                SharesSelector("merged 30/70", IdentityCalibration(matching_parts), {"heads": 0.3, "headless": 0.7}),
                PooledSelector("pooled", IdentityCalibration(matching_parts), IdentityCalibration(matching_parts)),
                PooledSelector("pooled isotonic", IdentityCalibration(matching_parts), IsotonicCalibration(matching_parts)),
            ],
            matching_part_base="heads",
            y_max1=300,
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
