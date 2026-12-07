import pytest

from src import config
from src.features import add_engineered_features
from src.predict import load_artifact, predict_proba, score_trip


@pytest.fixture(scope="module")
def artifact():
    if not config.FINAL_MODEL_PATH.exists():
        pytest.skip("model artifact not trained")
    return load_artifact()


def test_probabilities_are_valid(artifact, synthetic_trip):
    p = predict_proba(add_engineered_features(synthetic_trip), artifact)
    assert p.shape == (len(synthetic_trip), 4)
    assert abs(p.sum(1) - 1).max() < 1e-6


def test_risk_card_contract(artifact, synthetic_trip):
    card = score_trip(add_engineered_features(synthetic_trip), artifact, explain=True)
    assert 0 <= card["risk_score"] <= 100
    assert card["tier"] in {"Preferred", "Standard", "Watch", "Intervention"}
    assert isinstance(card["top_drivers"], list)


def test_faster_wetter_driving_scores_higher(artifact, synthetic_trip):
    calm = synthetic_trip.assign(speed=30.0, heart_rate=70.0, precipitation=0.0, visibility=16.0)
    risky = synthetic_trip.assign(speed=110.0, heart_rate=105.0, precipitation=10.0, visibility=3.0)
    s_calm = score_trip(add_engineered_features(calm), artifact)["risk_score"]
    s_risky = score_trip(add_engineered_features(risky), artifact)["risk_score"]
    assert s_risky > s_calm
