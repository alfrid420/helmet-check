"""Single-rider classification on the bundled sample photos."""
from predict import UNCERTAIN_BELOW, predict


def test_helmet_sample_classified_helmet(helmet_img):
    label, conf = predict(helmet_img)
    assert label == "Helmet"
    assert conf >= UNCERTAIN_BELOW  # a decided verdict, not a guess
    assert conf <= 100.0


def test_no_helmet_sample_classified_no_helmet(no_helmet_img):
    label, conf = predict(no_helmet_img)
    assert label == "No Helmet"
    assert conf >= UNCERTAIN_BELOW
    assert conf <= 100.0


def test_predict_is_deterministic(helmet_img):
    first = predict(helmet_img)
    second = predict(helmet_img)
    assert first[0] == second[0]
    assert abs(first[1] - second[1]) < 1e-6
