"""Use the trained model on any photo."""
import torch

from src.data import open_photo, to_model_input
from src.model import WasteCNN
from src.settings import CLASSES


def load_model(path, device):
    """Build an empty model and fill it with the saved weights."""
    model = WasteCNN()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model.to(device).eval()


@torch.no_grad()
def classify(model, photo_path, device):
    """Return (class name, probability) pairs, most likely first."""
    image = to_model_input(open_photo(photo_path))
    batch = image.unsqueeze(0).to(device)           # the model expects a batch, even of 1
    probabilities = model(batch).softmax(dim=1)[0].cpu()
    pairs = zip(CLASSES, probabilities.tolist())
    return sorted(pairs, key=lambda pair: pair[1], reverse=True)
