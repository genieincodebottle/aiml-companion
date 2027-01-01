"""Download the photos, clean them, split them and turn them into tensors."""
import hashlib
import random
import shutil
import ssl
import urllib.request
import zipfile
from collections import defaultdict
from http.client import HTTPException
from pathlib import Path

import certifi
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from src.settings import (BATCH_SIZE, CLASSES, DATA_DIR, IMAGE_SIZE, PHOTO_TYPES,
                          SEED)

# TrashNet by Gary Thung and Mindy Yang, MIT licence. The address names one exact
# commit, so everyone downloads the same file.
DATASET_URL = (
    "https://raw.githubusercontent.com/garythung/trashnet/"
    "6fa2b878c6c1b4304b91109070ce0edf9279bb31/data/dataset-resized.zip"
)
DATASET_SHA256 = "0bf472790f8b20e5c950d5b5012a9d38af0d3392efd65f8ce171334fc16b07c2"
DATASET_CLASSES = {"cardboard", "glass", "metal", "paper", "plastic", "trash"}


def find_photo_folder(search_in):
    """Return the folder that holds one subfolder per class, or None."""
    search_in = Path(search_in)
    if not search_in.exists():
        return None
    for folder in [search_in, *sorted(search_in.rglob(CLASSES[0]))]:
        candidate = folder.parent if folder.name == CLASSES[0] else folder
        if all((candidate / name).is_dir() for name in CLASSES):
            return candidate
    return None


def get_photo_folder(data_dir=DATA_DIR):
    """Use your own photos, a Kaggle dataset or an earlier download. Otherwise download."""
    data_dir = Path(data_dir)
    unpacking = data_dir / "unpacking"      # this file exists only while the zip is unpacked
    # my-photos comes first, because your folders may have the same names as TrashNet's.
    for place in [data_dir / "my-photos", "/kaggle/input", data_dir]:
        folder = find_photo_folder(place)
        if folder and not unpacking.exists():
            return folder

    if not set(CLASSES) <= DATASET_CLASSES:
        raise SystemExit(
            f"No folder in {data_dir} has a subfolder for each of these classes,\n"
            f"    {', '.join(CLASSES)}\n"
            "The names in CLASSES have to be the names of your folders.")

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "dataset-resized.zip"
    if not zip_path.exists():
        print("Downloading TrashNet, 43 MB. On a slow connection this takes a few minutes ...")
        partial = zip_path.with_suffix(".part")
        # Windows can hold expired certificates that make Python refuse GitHub.
        # certifi brings a current list, and the server is still verified.
        certificates = ssl.create_default_context(cafile=certifi.where())
        try:
            with urllib.request.urlopen(DATASET_URL, timeout=60,
                                        context=certificates) as reply:
                with open(partial, "wb") as file:
                    shutil.copyfileobj(reply, file)
        except (OSError, HTTPException) as error:
            raise SystemExit(
                f"The download failed ({error}).\n"
                "On Kaggle, attach the dataset or switch Internet on.\n"
                f"Anywhere else, open {DATASET_URL} in a browser\n"
                f"and save the file as {zip_path}"
            )
        partial.replace(zip_path)

    # A checksum is a fingerprint of the file. A different one means a broken download.
    if hashlib.sha256(zip_path.read_bytes()).hexdigest() != DATASET_SHA256:
        zip_path.unlink()
        raise SystemExit("The downloaded file is damaged. Run the same command again.")

    with zipfile.ZipFile(zip_path) as archive:
        photos = [name for name in archive.namelist()
                  if name.startswith("dataset-resized/") and name.endswith(".jpg")]
        unpacking.touch()
        archive.extractall(data_dir, members=photos)
        unpacking.unlink()
    return find_photo_folder(data_dir)


def list_photos(folder):
    """Return (path, class number) pairs, without photos that have two labels."""
    photos = []
    labels_by_content = defaultdict(set)
    for number, name in enumerate(CLASSES):
        for path in sorted((Path(folder) / name).iterdir()):
            if path.suffix.lower() not in PHOTO_TYPES:
                continue
            content = hashlib.sha256(path.read_bytes()).hexdigest()
            labels_by_content[content].add(number)
            photos.append((path, number, content))
    return [(path, number) for path, number, content in photos
            if len(labels_by_content[content]) == 1]


def split_photos(photos, seed=SEED):
    """Split each class 70 / 15 / 15 into training, validation and test photos."""
    splits = {"train": [], "val": [], "test": []}
    shuffler = random.Random(seed)
    for number in range(len(CLASSES)):
        group = [photo for photo in photos if photo[1] == number]
        shuffler.shuffle(group)
        train_end = int(len(group) * 0.70)
        val_end = int(len(group) * 0.85)
        splits["train"] += group[:train_end]
        splits["val"] += group[train_end:val_end]
        splits["test"] += group[val_end:]
    return splits


def open_photo(path):
    """Open one photo and return a 3 x 128 x 128 tensor of whole numbers, 0 to 255."""
    with Image.open(path) as file:
        photo = ImageOps.exif_transpose(file).convert("RGB")
    photo = v2.functional.resize(photo, IMAGE_SIZE)            # short side becomes 128
    photo = v2.functional.center_crop(photo, IMAGE_SIZE)       # cut the middle square
    return v2.functional.pil_to_tensor(photo)


# What the model receives. 0..255 becomes 0..1, and then -1..1.
to_model_input = v2.Compose([
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])

# Random changes that keep the label true. A flipped bottle is still a bottle.
augment = v2.Compose([
    v2.RandomHorizontalFlip(),
    v2.RandomVerticalFlip(),
    v2.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0), antialias=True),
    v2.ColorJitter(brightness=0.2, contrast=0.2),
])


class WastePhotos(Dataset):
    """Holds the resized photos in memory and hands them out one at a time."""

    def __init__(self, photos, augment_photos=False):
        self.images = torch.stack([open_photo(path) for path, _ in photos])
        self.labels = torch.tensor([number for _, number in photos])
        self.augment_photos = augment_photos

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index]
        if self.augment_photos:
            image = augment(image)
        return to_model_input(image), self.labels[index]


def make_loaders(splits, augment_training):
    """One loader per split. Only the training photos are shuffled and augmented."""
    train = WastePhotos(splits["train"], augment_photos=augment_training)
    return {
        "train": DataLoader(train, batch_size=BATCH_SIZE, shuffle=True),
        "val": DataLoader(WastePhotos(splits["val"]), batch_size=BATCH_SIZE),
        "test": DataLoader(WastePhotos(splits["test"]), batch_size=BATCH_SIZE),
    }
