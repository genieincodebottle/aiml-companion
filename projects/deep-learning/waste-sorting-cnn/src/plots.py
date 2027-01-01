"""Every picture the project draws. Each function returns a matplotlib figure."""
import matplotlib.pyplot as plt
import torch

from src.convolution import (HORIZONTAL_EDGES, VERTICAL_EDGES, convolve, max_pool,
                             relu)
from src.data import augment, open_photo, to_model_input
from src.settings import CLASSES

INK, BLUE, ORANGE = "#1e293b", "#2563eb", "#d97706"


def for_display(image):
    """matplotlib wants height x width x channel, PyTorch stores channel first."""
    return image.permute(1, 2, 0).numpy()


def plot_samples(photos, per_class=6):
    """A few photos of every class, one class per row."""
    figure, axes = plt.subplots(len(CLASSES), per_class,
                                figsize=(per_class * 1.7, len(CLASSES) * 1.75))
    for number, name in enumerate(CLASSES):
        paths = [path for path, label in photos if label == number]
        for column in range(per_class):
            axis = axes[number, column]
            axis.imshow(for_display(open_photo(paths[column * 7 % len(paths)])))
            axis.set_xticks([])
            axis.set_yticks([])
        axes[number, 0].set_ylabel(name, fontsize=12, color=INK)
    figure.tight_layout()
    return figure


def plot_augmentations(path, copies=7):
    """One photo, followed by random versions of it."""
    photo = open_photo(path)
    images = [photo] + [augment(photo) for _ in range(copies)]
    figure, axes = plt.subplots(1, len(images), figsize=(len(images) * 1.6, 2))
    for position, (axis, image) in enumerate(zip(axes, images)):
        axis.imshow(for_display(image))
        axis.set_title("original" if position == 0 else f"version {position}", fontsize=10)
        axis.axis("off")
    figure.tight_layout()
    return figure


def plot_convolution(path):
    """One photo, two hand-written kernels, then ReLU and pooling. No padding."""
    grey = open_photo(path).float().mean(dim=0).numpy() / 255
    vertical = convolve(grey, VERTICAL_EDGES)
    horizontal = convolve(grey, HORIZONTAL_EDGES)
    panels = [
        ("photo in grey", grey),
        ("vertical edges", vertical),
        ("horizontal edges", horizontal),
        ("vertical, after ReLU", relu(vertical)),
        ("after 2 x 2 pooling", max_pool(relu(vertical))),
    ]
    figure, axes = plt.subplots(1, len(panels), figsize=(len(panels) * 2.5, 3))
    for axis, (title, picture) in zip(axes, panels):
        axis.imshow(picture, cmap="gray")
        axis.set_title(f"{title}\n{picture.shape[0]} x {picture.shape[1]}", fontsize=10)
        axis.axis("off")
    figure.tight_layout()
    return figure


@torch.no_grad()
def plot_feature_maps(model, path, device, maps=8):
    """What the first and the last convolution layer of a trained model respond to."""
    batch = to_model_input(open_photo(path)).unsqueeze(0).to(device)
    first = model.features[:2](batch)[0].cpu()      # conv 1 + ReLU
    last = model.features[:11](batch)[0].cpu()      # up to conv 4 + ReLU
    figure, axes = plt.subplots(2, maps + 1, figsize=((maps + 1) * 1.45, 3.4))
    for row, (name, output) in enumerate([("first", first), ("fourth", last)]):
        axes[row, 0].imshow(for_display(open_photo(path)))
        axes[row, 0].set_title(f"{name} layer", fontsize=10)
        strongest = output.mean(dim=(1, 2)).argsort(descending=True)[:maps]
        for column, channel in enumerate(strongest, start=1):
            axes[row, column].imshow(output[channel], cmap="magma")
            axes[row, column].set_title(f"map {channel.item()}", fontsize=9)
    for axis in axes.flat:
        axis.axis("off")
    figure.tight_layout()
    return figure


def plot_curves(histories):
    """Loss and accuracy per epoch. One row per training run."""
    figure, axes = plt.subplots(len(histories), 2, squeeze=False,
                                figsize=(10, 3.4 * len(histories)))
    for row, (name, history) in enumerate(histories.items()):
        epochs = [line["epoch"] for line in history]
        for column, metric in enumerate(["loss", "accuracy"]):
            axis = axes[row, column]
            for part, colour in [("train", BLUE), ("val", ORANGE)]:
                values = [line[f"{part}_{metric}"] for line in history]
                axis.plot(epochs, values, color=colour, linewidth=2, label=part)
            axis.set_title(f"{name}, {metric}", fontsize=11, color=INK)
            axis.set_xlabel("epoch")
            axis.grid(alpha=0.25)
            axis.legend(frameon=False)
            if metric == "accuracy":
                axis.set_ylim(0, 1)
    figure.tight_layout()
    return figure


def plot_confusion_matrix(matrix):
    """Counts in the cells, shaded by the share of the true class."""
    share = matrix / matrix.sum(dim=1, keepdim=True)
    figure, axis = plt.subplots(figsize=(6.2, 5.4))
    axis.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            colour = "white" if share[row, column] > 0.5 else INK
            axis.text(column, row, matrix[row, column].item(),
                      ha="center", va="center", color=colour, fontsize=12)
    axis.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
    axis.set_yticks(range(len(CLASSES)), CLASSES)
    axis.set_xlabel("predicted class")
    axis.set_ylabel("true class")
    figure.tight_layout()
    return figure


def plot_mistakes(photos, truth, predicted, confidence, count=8):
    """The wrong answers the model was most sure about."""
    wrong = (truth != predicted).nonzero().flatten()
    wrong = wrong[confidence[wrong].argsort(descending=True)][:count]
    figure, axes = plt.subplots(2, count // 2, figsize=(count // 2 * 2.3, 5.4))
    for axis in axes.flat:
        axis.axis("off")
    for axis, index in zip(axes.flat, wrong.tolist()):
        axis.imshow(for_display(open_photo(photos[index][0])))
        axis.set_title(f"true {CLASSES[truth[index]]}\nsaid {CLASSES[predicted[index]]}, "
                       f"{confidence[index]:.0%}", fontsize=10)
    figure.tight_layout()
    return figure
