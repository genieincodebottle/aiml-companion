"""Every setting you may want to change, in one place."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"

# The order matters. The model outputs six numbers, and position 0 means cardboard.
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

PHOTO_TYPES = [".jpg", ".jpeg", ".png"]
DEMO_PHOTO = "metal/metal28.jpg"   # drawn in the pictures of augmentation and filters

IMAGE_SIZE = 128        # every photo becomes 128 x 128 pixels
BATCH_SIZE = 32         # photos per weight update
LEARNING_RATE = 0.001   # how far each update moves the weights
PLAIN_EPOCHS = 30       # passes over the training photos for the plain model
AUGMENTED_EPOCHS = 100  # changed photos are harder to learn, so it needs more
SEED = 42               # fixes the split and the random starting weights
