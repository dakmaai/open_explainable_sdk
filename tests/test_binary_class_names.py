"""Binary decisions: APPROVED / DECLINED by default, ``class_names`` to name the two outcomes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import dakma
from dakma_sdk.core import DakmaClient

NAMES = ["Low Risk", "High Risk"]


class StubModel:
    def __init__(self, proba: float) -> None:
        self._proba = proba

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.array([[1.0 - self._proba, self._proba]])


@pytest.fixture
def client() -> DakmaClient:
    return dakma.init(project="binary-names")


def _decide(client: DakmaClient, proba: float, **kwargs: Any):
    @client.explain(**kwargs)
    def score(model, row):
        return model.predict_proba(row)

    return score(StubModel(proba), {"x": 1.0})


@pytest.mark.parametrize("proba, expected", [(0.8, "High Risk"), (0.2, "Low Risk"), (0.5, "High Risk")])
def test_class_names_label_the_decision(client: DakmaClient, proba: float, expected: str) -> None:
    event = _decide(client, proba, class_names=NAMES)
    assert event.decision.value == expected
    assert event.decision.score == pytest.approx(proba)
    assert event.decision.threshold == 0.5


def test_default_labels_are_unchanged(client: DakmaClient) -> None:
    assert _decide(client, 0.8).decision.value == "APPROVED"
    assert _decide(client, 0.2).decision.value == "DECLINED"


def test_threshold_still_applies_with_class_names(client: DakmaClient) -> None:
    assert _decide(client, 0.6, class_names=NAMES, threshold=0.7).decision.value == "Low Risk"


@pytest.mark.parametrize("names", [[], ["only"], ["a", "b", "c"]])
def test_class_names_must_be_two_names(client: DakmaClient, names: list) -> None:
    with pytest.raises(ValueError, match="exactly two"):
        client.explain(class_names=names)


def test_model_handle_explain_uses_class_names(client: DakmaClient) -> None:
    classifier = StubModel(0.9)
    handle = client.model(name="risk", version="1", artifact=classifier)

    @handle.explain(class_names=NAMES)
    def predict(x):
        return classifier.predict_proba(x)

    assert predict({"x": 1.0}).decision.value == "High Risk"


def test_integrated_gradients_uses_class_names(client: DakmaClient) -> None:
    handle = client.model(name="mlp", version="1")

    @handle.explain_integrated_gradients(class_names=NAMES)
    def predict(x):
        return [0.7, 0.3]

    assert predict([1.0, 2.0]).decision.value == "Low Risk"


def test_names_reach_the_audit_log_and_reports(client: DakmaClient) -> None:
    event = _decide(client, 0.8, class_names=NAMES)
    assert client.export_audit_log()[-1]["audit_event"]["decision"]["value"] == "High Risk"
    markdown = event.as_markdown_table()
    assert "High Risk" in markdown
    assert "APPROVED" not in markdown
    assert event.explanation.plain_language.startswith("High Risk")
