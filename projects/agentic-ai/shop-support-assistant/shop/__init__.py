"""A support assistant for a made-up online electronics shop. One file per skill."""

import os

# Hide harmless warnings that are printed while the local models load.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
