"""Settings. Change them here, not inside the other files."""

import datetime
import json
import os
from pathlib import Path

try:
    from dotenv import dotenv_values, find_dotenv
except ImportError:
    dotenv_values = None  # steps 1 to 10 run without python-dotenv

_from_file = {}


class Problem(Exception):
    """Something the person running the project can fix. The message says how."""


def read_env():
    """Reads .env. The app calls it again on each click, so a key you add while it is open works at once."""
    file = find_dotenv(usecwd=True) if dotenv_values else ""  # a .env in a parent folder also works
    if not file:
        return
    # Some Windows tools save text files as UTF-16, which starts with one of these two marks.
    encoding = "utf-16" if Path(file).read_bytes()[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    for name, value in dotenv_values(file, encoding=encoding).items():
        # A variable you set in the terminal wins over the file.
        if value and os.environ.get(name) in (None, "", _from_file.get(name)):
            os.environ[name] = _from_file[name] = value


read_env()

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
STATE = ROOT / ".state"  # saved chats and traces, not in git

SMALL_MODEL = "gemini-3.5-flash-lite"
LARGE_MODEL = "gemini-3.8-flash"
MODEL = os.environ.get("MODEL") or SMALL_MODEL
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # for search. It runs on your computer
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # a reranker, open weights. About 80 MB, and only if you use it
DECISION_MODEL = "fastino/GLiNER2.5-Decide"  # open weights. It also runs on your computer

PAGES = 3  # how many help pages the model gets for each question
RERANK = False  # True puts the search results in a new order before the model reads them
SHORT_LIST = 10  # how many pages the vector database hands to the reranker
MAX_STEPS = 10  # after this many model calls, a person takes over
APPROVAL_ABOVE = 200  # dollars. A person approves any refund above this
RETURN_DAYS = 30
FAULTY_DAYS = 365

# The shop's date is fixed, so that every run gives the same result.
TODAY = datetime.date(2027, 3, 1)


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))
