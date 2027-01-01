"""Run the project one step at a time, in this order.

    python run.py check              versions, device and a small test sum
    python run.py data               download the photos, split them, draw samples
    python run.py filters            what a convolution does to one photo
    python run.py shapes             the size of the data after every layer
    python run.py train plain        train on the photos as they are
    python run.py train augmented    train on photos that change a little every time
    python run.py evaluate           score the augmented model on the test photos
    python run.py predict my.jpg     classify your own photo

    python run.py all                everything above except predict
    python run.py test               the automated tests

Add --epochs 2 to train or all for a quick first run. Two more recipes, dropout and
both, and --seed 1 are there for the comparison in the article.

Pictures, scores and trained weights are saved in the folder artifacts.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

try:
    import matplotlib
    import torch
    import torchvision  # noqa: F401
    import certifi  # noqa: F401
except ImportError as error:
    raise SystemExit(
        f"{error}.\nActivate the virtual environment, then run\n"
        "    pip install -r requirements.txt")

matplotlib.use("Agg")                       # draw into files, no window needed

from src import plots
from src.data import get_photo_folder, list_photos, make_loaders, split_photos
from src.device import describe_device, pick_device
from src.evaluate import class_report, confusion_matrix, predict_all, print_report
from src.model import WasteCNN, print_shapes
from src.predict import classify, load_model
from src.settings import (ARTIFACTS_DIR, AUGMENTED_EPOCHS, CLASSES, DEMO_PHOTO,
                          PHOTO_TYPES, PLAIN_EPOCHS, SEED)
from src.train import fit

RECIPES = {
    "plain": {"augment_training": False, "dropout": 0.0, "epochs": PLAIN_EPOCHS},
    "augmented": {"augment_training": True, "dropout": 0.0, "epochs": AUGMENTED_EPOCHS},
    "dropout": {"augment_training": False, "dropout": 0.3, "epochs": AUGMENTED_EPOCHS},
    "both": {"augment_training": True, "dropout": 0.3, "epochs": AUGMENTED_EPOCHS},
}

# What to run after each step. It is printed at the end, so nobody has to look it up.
NEXT_STEP = {
    "check": "data", "data": "filters", "filters": "shapes", "shapes": "train plain",
    "train plain": "train augmented", "train augmented": "evaluate",
    "evaluate": "predict my.jpg", "all": "predict my.jpg",
}


def print_next_step(step, names):
    done = f"train {names[0]}" if step == "train" else step
    if done in NEXT_STEP:
        print(f"\nnext    python run.py {NEXT_STEP[done]}")


def save_figure(figure, name):
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    path = ARTIFACTS_DIR / f"{name}.png"
    figure.savefig(path, dpi=110, bbox_inches="tight")
    print(f"saved {path.relative_to(ARTIFACTS_DIR.parent)}")


def load_splits():
    photos = list_photos(get_photo_folder())
    for number, name in enumerate(CLASSES):
        count = sum(label == number for _, label in photos)
        if count < 10:
            raise SystemExit(
                f"The class {name} has {count} usable photos and needs at least 10.\n"
                f"Only {', '.join(PHOTO_TYPES)} files count. Export HEIC photos as JPEG first.")
    return split_photos(photos)


def model_path(recipe):
    path = ARTIFACTS_DIR / f"model_{recipe}.pt"
    if not path.exists():
        raise SystemExit(f"There is no trained model yet. "
                         f"Run  python run.py train {recipe}  first.")
    return path


def demo_photo():
    path = get_photo_folder() / DEMO_PHOTO
    if not path.is_file():
        raise SystemExit(f"There is no photo {path}\n"
                         "Set DEMO_PHOTO in src/settings.py to one of your photos.")
    return path


def load_trained_model(device):
    path = model_path("augmented")
    try:
        return load_model(path, device)
    except RuntimeError:
        raise SystemExit(
            "The saved model doesn't fit the code any more. That happens after a change to\n"
            "the image size, the blocks or the classes. Train it again with\n"
            "    python run.py train augmented")


def step_check():
    describe_device(pick_device())


def step_data():
    folder = get_photo_folder()
    splits = load_splits()
    print(f"photos are in {folder}\n")
    print(f"{'class':<12}{'train':>7}{'val':>7}{'test':>7}")
    for number, name in enumerate(CLASSES):
        counts = [sum(label == number for _, label in splits[part])
                  for part in ("train", "val", "test")]
        print(f"{name:<12}{counts[0]:>7}{counts[1]:>7}{counts[2]:>7}")
    print(f"{'total':<12}{len(splits['train']):>7}{len(splits['val']):>7}"
          f"{len(splits['test']):>7}\n")
    torch.manual_seed(SEED)
    save_figure(plots.plot_samples(splits["train"]), "samples")
    save_figure(plots.plot_augmentations(demo_photo()), "augmentations")


def step_shapes():
    print_shapes(WasteCNN())


def step_filters():
    save_figure(plots.plot_convolution(demo_photo()), "convolution")


def step_train(recipe, epochs=None, seed=SEED):
    options = RECIPES[recipe]
    epochs = epochs or options["epochs"]
    device = pick_device()
    print(f"training the {recipe} recipe on {device} for {epochs} epochs")
    loaders = make_loaders(load_splits(), options["augment_training"])
    torch.manual_seed(seed)                 # random starting weights
    model = WasteCNN(dropout=options["dropout"])
    history = fit(model, loaders, device, epochs)

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), ARTIFACTS_DIR / f"model_{recipe}.pt")
    (ARTIFACTS_DIR / f"history_{recipe}.json").write_text(json.dumps(history, indent=1))
    histories = {}
    for name in RECIPES:
        path = ARTIFACTS_DIR / f"history_{name}.json"
        if path.exists():
            histories[name] = json.loads(path.read_text())
    save_figure(plots.plot_curves(histories), "curves")


def step_evaluate():
    device = pick_device()
    model = load_trained_model(device)
    splits = load_splits()
    loader = make_loaders(splits, augment_training=False)["test"]
    truth, predicted, confidence = predict_all(model, loader, device)
    matrix = confusion_matrix(truth, predicted)
    print_report(matrix)
    print()
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps({
        "test_accuracy": matrix.diag().sum().item() / matrix.sum().item(),
        "classes": class_report(matrix),
        "confusion_matrix": matrix.tolist(),
    }, indent=1))
    save_figure(plots.plot_confusion_matrix(matrix), "confusion_matrix")
    save_figure(plots.plot_mistakes(splits["test"], truth, predicted, confidence),
                "mistakes")
    save_figure(plots.plot_feature_maps(model, demo_photo(), device),
                "feature_maps")


def step_predict(photo_paths):
    device = pick_device()
    model = load_trained_model(device)
    for photo_path in photo_paths:
        if not Path(photo_path).is_file():
            here = sorted(path.name for path in Path().iterdir()
                          if path.suffix.lower() in PHOTO_TYPES)
            found = f"The photos in this folder are {', '.join(here[:10])}\n" if here else ""
            raise SystemExit(f"There is no file called {photo_path}\n{found}"
                             "A name with spaces needs quotes, for example \"my photo.jpg\".\n"
                             "Copy your photo into this folder, or try one from the dataset,\n"
                             "    python run.py predict data/dataset-resized/glass/glass1.jpg")
        try:
            answers = classify(model, photo_path, device)
        except OSError:
            raise SystemExit(f"{photo_path} is damaged or not an image this program can read.\n"
                             "iPhones save HEIC files. Export the photo as JPEG first.")
        print(photo_path)
        for name, probability in answers[:3]:
            print(f"  {name:<12}{probability:>7.1%}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", nargs="?",
                        choices=["check", "data", "filters", "shapes", "train",
                                 "evaluate", "predict", "all", "test"])
    parser.add_argument("names", nargs="*",
                        help="plain or augmented after train, photo files after predict")
    parser.add_argument("--epochs", type=int, help="overrides the recipe")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="other random starting weights, the split stays the same")
    options = parser.parse_args()

    if options.epochs is not None and options.epochs < 1:
        parser.error("--epochs needs a number from 1 up")
    if options.step is None:
        print(__doc__)
        return
    if options.step == "train":
        if len(options.names) != 1 or options.names[0] not in RECIPES:
            parser.error("say which recipe, train plain or train augmented")
        step_train(options.names[0], options.epochs, options.seed)
    elif options.step == "predict":
        if not options.names:
            parser.error("name at least one photo, for example predict my.jpg")
        step_predict(options.names)
    elif options.step == "all":
        step_check()
        step_data()
        step_filters()
        step_shapes()
        step_train("plain", options.epochs)
        step_train("augmented", options.epochs)
        step_evaluate()
    elif options.step == "test":
        project = Path(__file__).resolve().parent
        raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "-q"], cwd=project))
    else:
        {"check": step_check, "data": step_data, "filters": step_filters,
         "shapes": step_shapes, "evaluate": step_evaluate}[options.step]()
    print_next_step(options.step, options.names)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("\nStopped. A training run is only saved when it finishes.")
