"""Shared fixtures. Tests never import app.py (Streamlit UI); they
exercise the importable pipeline modules only, so CI stays light
apart from the model files already in the repo."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

SAMPLES = os.path.join(ROOT, "samples")


def load_sample(name):
    import cv2

    path = os.path.join(SAMPLES, name)
    if not os.path.isfile(path):
        pytest.skip(f"sample not in repo: {name}")
    img = cv2.imread(path)
    assert img is not None, f"sample unreadable: {name}"
    return img


@pytest.fixture(scope="session")
def helmet_img():
    return load_sample("sample_helmet.jpg")


@pytest.fixture(scope="session")
def no_helmet_img():
    return load_sample("sample_no_helmet.jpg")


@pytest.fixture(scope="session")
def multi_img():
    return load_sample("multi_mixed.jpg")
