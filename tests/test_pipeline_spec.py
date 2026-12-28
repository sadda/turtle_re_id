from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from wildlife_datasets.datasets import WildlifeDataset

import animal_re_id.similarity.pipeline_spec as pipeline_spec_module
from animal_re_id.similarity.pipeline_spec import SinglePipelineSpec, WildfusionPipelineSpec


class FakeSimilarityPipeline:
    def __init__(self, similarity: NDArray[np.floating]) -> None:
        self.similarity = similarity
        self.calls: list[tuple[Any, Any]] = []

    def __call__(self, query: Any, database: Any) -> NDArray[np.floating]:
        self.calls.append((query, database))
        return self.similarity.copy()


class FakePairSelectorNoMask:
    pass


class FakePairSelectorWithMask:
    def __init__(self, mask: NDArray[np.bool_]) -> None:
        self.mask = mask
        self.calls: list[tuple[Any, Any]] = []

    def get_ignore_mask(self, query: Any, database: Any) -> NDArray[np.bool_]:
        self.calls.append((query, database))
        return self.mask


class TestSinglePipelineSpec:
    def test_compute_before_build_raises(self) -> None:
        spec = SinglePipelineSpec("dino", pipeline_fun=lambda **kw: FakeSimilarityPipeline(np.zeros((1, 1))))
        with pytest.raises(RuntimeError, match="dino"):
            spec.compute("q", "d", pair_selector=FakePairSelectorNoMask())

    def test_build_invokes_pipeline_fun_with_device_and_cache_prefix(self) -> None:
        received: dict[str, Any] = {}

        def pipeline_fun(device: str, cache_prefix: str | None) -> FakeSimilarityPipeline:
            received["device"] = device
            received["cache_prefix"] = cache_prefix
            return FakeSimilarityPipeline(np.zeros((1, 1)))

        spec = SinglePipelineSpec("dino", pipeline_fun=pipeline_fun)
        spec.build(device="cuda", cache_prefix="prefix")
        assert received == {"device": "cuda", "cache_prefix": "prefix"}

    def test_compute_no_mask_capability_returns_similarity_unchanged(self, simple_wildlife_dataset: WildlifeDataset) -> None:
        similarity = np.array([[1.0, 2.0], [3.0, 4.0]])
        spec = SinglePipelineSpec("dino", pipeline_fun=lambda **kw: FakeSimilarityPipeline(similarity))
        spec.build(device="cpu", cache_prefix=None)

        result = spec.compute(simple_wildlife_dataset, simple_wildlife_dataset, pair_selector=FakePairSelectorNoMask())
        assert np.array_equal(result, similarity)

    def test_compute_excludes_only_mask_true_entries(self, simple_wildlife_dataset: WildlifeDataset) -> None:
        similarity = np.array([[1.0, 2.0], [3.0, 4.0]])
        spec = SinglePipelineSpec("dino", pipeline_fun=lambda **kw: FakeSimilarityPipeline(similarity))
        spec.build(device="cpu", cache_prefix=None)
        ignore_mask = np.array([[True, False], [False, False]])
        pair_selector = FakePairSelectorWithMask(ignore_mask)

        result = spec.compute(simple_wildlife_dataset, simple_wildlife_dataset, pair_selector=pair_selector)
        assert result[0, 0] == -np.inf
        assert result[0, 1] == 2.0
        assert result[1, 0] == 3.0
        assert result[1, 1] == 4.0
        assert pair_selector.calls == [(simple_wildlife_dataset, simple_wildlife_dataset)]

    def test_compute_all_false_mask_returns_similarity_unchanged(self, simple_wildlife_dataset: WildlifeDataset) -> None:
        similarity = np.array([[1.0, 2.0], [3.0, 4.0]])
        spec = SinglePipelineSpec("dino", pipeline_fun=lambda **kw: FakeSimilarityPipeline(similarity))
        spec.build(device="cpu", cache_prefix=None)
        ignore_mask = np.zeros((2, 2), dtype=bool)
        pair_selector = FakePairSelectorWithMask(ignore_mask)

        result = spec.compute(simple_wildlife_dataset, simple_wildlife_dataset, pair_selector=pair_selector)
        assert np.array_equal(result, similarity)

    def test_compute_wraps_query_and_database(self, simple_wildlife_dataset: WildlifeDataset) -> None:
        pipeline = FakeSimilarityPipeline(np.array([[1.0]]))
        spec = SinglePipelineSpec("dino", pipeline_fun=lambda **kw: pipeline)
        spec.build(device="cpu", cache_prefix=None)
        query = simple_wildlife_dataset.get_subset([0, 1])
        database = simple_wildlife_dataset.get_subset([2, 3])
        spec.compute(query, database, pair_selector=FakePairSelectorNoMask())
        query_image, database_image = pipeline.calls[0]
        assert query_image.dataset is query
        assert database_image.dataset is database

    def test_name_and_B_are_stored(self) -> None:
        spec = SinglePipelineSpec("dino", pipeline_fun=lambda **kw: None, B=7)
        assert spec.name == "dino"
        assert spec.B == 7


class FakeWildfusionSimilarity:
    instances: list["FakeWildfusionSimilarity"] = []

    def __init__(self, pipeline1: Any, pipeline2: Any, B: int | None) -> None:
        self.pipeline1 = pipeline1
        self.pipeline2 = pipeline2
        self.B = B
        self.pair_selector: Any = None
        self.call_args: tuple[Any, Any] | None = None
        FakeWildfusionSimilarity.instances.append(self)

    def set_pair_selector(self, pair_selector: Any) -> None:
        self.pair_selector = pair_selector

    def __call__(self, query: Any, database: Any) -> NDArray[np.floating]:
        self.call_args = (query, database)
        return np.array([[0.5, -0.5], [0.1, 0.9]])


class TestWildfusionPipelineSpec:
    @pytest.fixture(autouse=True)
    def patch_wildfusion(self, monkeypatch: pytest.MonkeyPatch) -> None:
        FakeWildfusionSimilarity.instances = []
        monkeypatch.setattr(pipeline_spec_module, "Wildfusion_Similarity", FakeWildfusionSimilarity)

    def test_compute_before_build_raises(self) -> None:
        spec = WildfusionPipelineSpec("fusion", pipeline1_fun=lambda **kw: "p1", pipeline2_fun=lambda **kw: "p2")
        with pytest.raises(RuntimeError, match="fusion"):
            spec.compute("q", "d", pair_selector=FakePairSelectorNoMask())

    def test_build_constructs_both_pipelines_and_wildfusion(self) -> None:
        calls: list[tuple[str, str, str | None]] = []

        def pipeline1_fun(device: str, cache_prefix: str | None) -> str:
            calls.append(("p1", device, cache_prefix))
            return "pipeline1"

        def pipeline2_fun(device: str, cache_prefix: str | None) -> str:
            calls.append(("p2", device, cache_prefix))
            return "pipeline2"

        spec = WildfusionPipelineSpec("fusion", pipeline1_fun, pipeline2_fun, B=3)
        spec.build(device="cuda", cache_prefix="pre")

        assert calls == [("p1", "cuda", "pre"), ("p2", "cuda", "pre")]
        fusion = FakeWildfusionSimilarity.instances[0]
        assert fusion.pipeline1 == "pipeline1"
        assert fusion.pipeline2 == "pipeline2"
        assert fusion.B == 3

    def test_compute_sets_pair_selector_and_returns_similarity(self) -> None:
        spec = WildfusionPipelineSpec("fusion", lambda **kw: "p1", lambda **kw: "p2")
        spec.build(device="cpu", cache_prefix=None)
        pair_selector = FakePairSelectorNoMask()

        result = spec.compute("query", "database", pair_selector=pair_selector)

        fusion = FakeWildfusionSimilarity.instances[0]
        assert fusion.pair_selector is pair_selector
        assert fusion.call_args == ("query", "database")
        assert result[0, 0] == 0.5
        assert result[0, 1] == -0.5
