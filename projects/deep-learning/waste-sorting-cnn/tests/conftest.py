"""Small made-up photos, so the tests need no download and no GPU."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.settings import CLASSES

COLOURS = [(200, 60, 60), (60, 200, 60), (60, 60, 200),
           (200, 200, 60), (200, 60, 200), (60, 200, 200)]


@pytest.fixture(scope="session")
def photo_folder(tmp_path_factory):
    """20 noisy photos per class. Every class has its own colour."""
    folder = tmp_path_factory.mktemp("photos")
    random = np.random.default_rng(0)
    for name, colour in zip(CLASSES, COLOURS):
        (folder / name).mkdir()
        for number in range(1, 21):
            noise = random.integers(-40, 40, size=(96, 128, 3))
            pixels = np.clip(np.array(colour) + noise, 0, 255).astype(np.uint8)
            Image.fromarray(pixels).save(folder / name / f"{name}{number}.jpg")
    return folder
