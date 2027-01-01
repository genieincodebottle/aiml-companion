import hashlib
import shutil
import zipfile

import pytest
import torch
from PIL import Image

from src import data
from src.settings import CLASSES


def test_split_uses_every_photo_exactly_once(photo_folder):
    photos = data.list_photos(photo_folder)
    splits = data.split_photos(photos)
    assert [len(splits[part]) for part in ("train", "val", "test")] == [84, 18, 18]
    together = splits["train"] + splits["val"] + splits["test"]
    assert sorted(together) == sorted(photos)
    assert len(set(together)) == len(photos)


def test_split_is_the_same_every_time(photo_folder):
    photos = data.list_photos(photo_folder)
    assert data.split_photos(photos) == data.split_photos(photos)


def test_photo_with_two_labels_is_dropped(photo_folder, tmp_path):
    copy = tmp_path / "photos"
    shutil.copytree(photo_folder, copy)
    shutil.copy(copy / "glass" / "glass1.jpg", copy / "metal" / "metal99.jpg")
    names = {path.name for path, _ in data.list_photos(copy)}
    assert "glass1.jpg" not in names and "metal99.jpg" not in names
    assert len(names) == 119


def test_folder_is_found_below_other_folders(photo_folder, tmp_path):
    nested = tmp_path / "datasets" / "someone" / "trash" / "dataset-resized"
    shutil.copytree(photo_folder, nested)
    assert data.find_photo_folder(tmp_path) == nested
    assert data.find_photo_folder(tmp_path / "missing") is None


@pytest.mark.parametrize("mode, size", [
    ("RGB", (512, 384)), ("RGB", (300, 900)), ("L", (128, 128)),
    ("RGBA", (200, 150)), ("RGB", (50, 40)),
])
def test_any_photo_becomes_the_same_shape(tmp_path, mode, size):
    path = tmp_path / "photo.png"
    Image.new(mode, size).save(path)
    image = data.open_photo(path)
    assert image.shape == (3, 128, 128)
    assert image.dtype == torch.uint8


def test_phone_rotation_is_applied(tmp_path):
    """Phones store a sideways photo plus a note that says how to turn it."""
    photo = Image.new("RGB", (200, 100), "black")
    photo.paste("white", (0, 0, 100, 100))      # the left half is white
    exif = photo.getexif()
    exif[0x0112] = 6                            # turn by 90 degrees to view
    path = tmp_path / "phone.jpg"
    photo.save(path, exif=exif, quality=95)
    image = data.open_photo(path).float()
    assert image[:, :40].mean() > 200           # now the top half is white
    assert image[:, -40:].mean() < 50


def test_model_input_runs_from_minus_one_to_one():
    pixels = torch.tensor([0, 255], dtype=torch.uint8).reshape(1, 1, 2).repeat(3, 1, 1)
    image = data.to_model_input(pixels)
    assert image.min().item() == -1.0 and image.max().item() == 1.0


def test_only_training_photos_are_augmented(photo_folder):
    loaders = data.make_loaders(data.split_photos(data.list_photos(photo_folder)), True)
    assert not torch.equal(loaders["train"].dataset[0][0], loaders["train"].dataset[0][0])
    for part in ("val", "test"):
        assert torch.equal(loaders[part].dataset[0][0], loaders[part].dataset[0][0])


def test_failed_download_explains_what_to_do(tmp_path, monkeypatch):
    def no_internet(*args, **kwargs):
        raise OSError("no internet")
    monkeypatch.setattr(data.urllib.request, "urlopen", no_internet)
    monkeypatch.setattr(data, "find_photo_folder", lambda place: None)  # Kaggle has one
    with pytest.raises(SystemExit, match="open https://"):
        data.get_photo_folder(tmp_path)


def test_damaged_download_is_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "find_photo_folder", lambda place: None)
    zip_path = tmp_path / "dataset-resized.zip"
    zip_path.write_bytes(b"half a file")
    with pytest.raises(SystemExit, match="damaged"):
        data.get_photo_folder(tmp_path)
    assert not zip_path.exists()


def test_own_classes_work(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CLASSES", ["cat", "dog"])
    for name in ["cat", "dog"]:
        (tmp_path / "dataset-resized" / name).mkdir(parents=True)
        (tmp_path / "my-photos" / name).mkdir(parents=True)
        size = (8, 8) if name == "cat" else (9, 9)      # two different files
        Image.new("RGB", size).save(tmp_path / "my-photos" / name / "1.PNG")
    folder = data.get_photo_folder(tmp_path)
    assert folder == tmp_path / "my-photos"         # even if TrashNet has the same names
    assert [number for _, number in data.list_photos(folder)] == [0, 1]


def test_class_order_is_alphabetical():
    assert CLASSES == sorted(CLASSES)


def test_an_interrupted_unpacking_is_repeated(tmp_path, monkeypatch):
    zip_path = tmp_path / "dataset-resized.zip"
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name in data.CLASSES:
            archive.writestr(f"dataset-resized/{name}/1.jpg", name)
    monkeypatch.setattr(data, "DATASET_SHA256",
                        hashlib.sha256(zip_path.read_bytes()).hexdigest())
    for name in data.CLASSES:                           # six folders, still empty
        (tmp_path / "dataset-resized" / name).mkdir(parents=True)
    (tmp_path / "unpacking").touch()
    folder = data.get_photo_folder(tmp_path)
    assert (folder / "trash" / "1.jpg").exists()
    assert not (tmp_path / "unpacking").exists()


def test_a_misspelled_class_is_explained_before_any_download(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CLASSES", ["cat", "dog"])
    (tmp_path / "my-photos" / "cats").mkdir(parents=True)
    with pytest.raises(SystemExit, match="cat, dog"):
        data.get_photo_folder(tmp_path)
