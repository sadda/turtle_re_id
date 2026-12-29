import pandas as pd
import pytest

from animal_re_id.verification import ANSWER_DIFFERENT, PREDICTION_NEW, answers_to_predictions


@pytest.mark.parametrize(
    ("identities", "encounters", "prediction"),
    [
        (["t1", "t1"], [1, 2], PREDICTION_NEW),
        (["t1", "t2"], [1, 2], None),
        (["unknown", "unknown"], [1, 1], PREDICTION_NEW),
        (["unknown", "unknown"], [1, 2], None),
    ],
)
def test_different_applies_only_to_the_same_candidate(identities, encounters, prediction):
    # Image Comparator leaves the other comparisons of a rejected candidate blank.
    answers = pd.DataFrame({"encounter1": ["query", "query"], "encounter2": encounters, "identity2": identities, "answer": [ANSWER_DIFFERENT, None]})
    result = answers_to_predictions(answers)
    assert result.to_dict("records") == [{"encounter": "query", "prediction": prediction}]
