from .datasets import MatchingDataset, Melops, SeaTurtleID2022, StripeSpotter, TurtlesOfSMSRC, TurtlewatchEgypt_New


def get_matching_dataset(dataset_name: str, paths: dict, view: str | None = "bbox") -> MatchingDataset:
    if dataset_name == "TurtlewatchEgypt":
        matching_dataset_class = TurtlewatchEgypt_New
        dataset_kwargs = {"view": view, "remove_unknown": True}
    elif dataset_name == "SeaTurtleID2022":
        matching_dataset_class = SeaTurtleID2022
        dataset_kwargs = {"view": view}
    elif dataset_name == "TurtlesOfSMSRC":
        matching_dataset_class = TurtlesOfSMSRC
        dataset_kwargs = {"view": view}
    elif dataset_name == "StripeSpotter":
        matching_dataset_class = StripeSpotter
        dataset_kwargs = {}
    elif dataset_name == "Melops":
        matching_dataset_class = Melops
        dataset_kwargs = {"view": view}
    else:
        raise ValueError(f"Dataset {dataset_name} not known")

    return matching_dataset_class.from_paths(paths, dataset_kwargs=dataset_kwargs)
