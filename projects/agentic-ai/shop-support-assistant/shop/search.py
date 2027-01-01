"""Skill 1, context engineering. Find the help pages that fit a question, and answer from them.

There are two ways to search here. HelpPages searches by meaning, with an embedding model and a vector database.
WordSearch matches words. The assistant uses the first one, and step 2 measures the difference.
"""

import json
import math
import re
from collections import Counter
from functools import lru_cache

from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient, models

from .config import DATA, EMBED_MODEL, PAGES, RERANK, RERANK_MODEL, ROOT, SHORT_LIST, Problem


@lru_cache(maxsize=1)
def embedding_model():
    """Turns a text into a list of numbers. Texts with similar meanings get similar numbers.
    It runs on your computer, so it needs no key. The first run downloads it, about 70 MB."""
    try:
        return TextEmbedding(EMBED_MODEL, cache_dir=str(ROOT / ".models"))
    except Exception as error:
        raise Problem("The embedding model could not be downloaded or opened. Check your internet connection, delete the "
                      f".models folder if there is one, and try again.\n({error})") from error


@lru_cache(maxsize=1)
def reranker():
    """Reads a question and a page together and scores how well they fit. It runs on your computer."""
    try:
        return TextCrossEncoder(RERANK_MODEL, cache_dir=str(ROOT / ".models"))
    except Exception as error:
        raise Problem("The reranker could not be downloaded or opened. Check your internet connection, delete the "
                      f".models folder if there is one, and try again.\n({error})") from error


@lru_cache(maxsize=4)
def vector_database(folder, versions):
    """Qdrant, running in memory. It holds one vector for each help page.
    The versions change when you edit or add a page, and then this runs again."""
    pages = {p.stem: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.md"))}
    vectors = list(embedding_model().embed(list(pages.values())))
    database = QdrantClient(":memory:")
    database.create_collection("help", vectors_config=models.VectorParams(size=len(vectors[0]),
                                                                        distance=models.Distance.COSINE))
    database.upsert("help", [models.PointStruct(id=i, vector=vector.tolist(), payload={"page": name, "text": text})
                             for i, ((name, text), vector) in enumerate(zip(pages.items(), vectors))])
    return database


class HelpPages:
    """Search by meaning. With rerank on, a second model puts the results in a new order."""

    def __init__(self, folder=DATA / "help", rerank=RERANK):
        self.rerank = rerank
        versions = tuple((p.name, p.stat().st_mtime_ns) for p in sorted(folder.glob("*.md")))
        self.database = vector_database(folder, versions)

    def search(self, question, top=PAGES):
        """Embed the question, then ask the database for the pages whose vectors are closest to it.
        To rerank, take a longer list from the database, score each page again and keep the best ones."""
        vector = next(iter(embedding_model().query_embed([question]))).tolist()
        limit = max(top, SHORT_LIST) if self.rerank else top
        pages = [point.payload for point in self.database.query_points("help", query=vector, limit=limit).points]
        if self.rerank and pages:
            scores = reranker().rerank(question, [page["text"] for page in pages])
            pages = [page for _, page in sorted(zip(scores, pages), key=lambda pair: -pair[0])]
        return pages[:top]


# Very common words say nothing about which page is the right one.
COMMON = set("a an and any are as at be by can do does for from get got have how i if in is it "
             "me my of on or our so still that the them then there this to was we what when will with you your".split())


def words(text):
    found = re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))
    # Drop a final "s", so that "refunds" matches "refund".
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in found if w not in COMMON]


class WordSearch:
    """The older way. It finds a page only if the page uses the same words as the question."""

    def __init__(self, folder=DATA / "help"):
        self.pages = {p.stem: p.read_text(encoding="utf-8") for p in sorted(folder.glob("*.md"))}
        self.counts = {name: Counter(words(text)) for name, text in self.pages.items()}

    def search(self, question, top=PAGES):
        """Score each page with BM25. A word counts more when few pages contain it."""
        average = sum(sum(c.values()) for c in self.counts.values()) / len(self.counts)
        scores = {}
        for name, count in self.counts.items():
            length = sum(count.values())
            for word in set(words(question)):
                pages_with_word = sum(word in c for c in self.counts.values())
                if word in count:
                    rare = math.log(1 + (len(self.counts) - pages_with_word + 0.5) / (pages_with_word + 0.5))
                    often = count[word] * 2.5 / (count[word] + 1.5 * (0.25 + 0.75 * length / average))
                    scores[name] = scores.get(name, 0) + rare * often
        best = sorted(scores, key=scores.get, reverse=True)[:top]
        return [{"page": name, "text": self.pages[name]} for name in best]


PROMPT = """You are the support assistant for an online electronics shop.
Answer the customer's question using only the help pages below.
If the pages don't answer it, say that you don't know and that a colleague can help.

Reply with JSON only, in this form.
{{"verdict": "yes, no, info or not_covered", "reply": "at most two sentences", "page": "name of the page you used, or null"}}
Use yes or no when the customer asks a yes or no question, info for other questions,
and not_covered when the pages don't have the answer.

Help pages
{pages}"""


def answer(question, model, pages):
    found = pages.search(question)
    text = "\n\n".join(f"[{p['page']}]\n{p['text']}" for p in found) or "(no page matched)"
    reply = model.ask(PROMPT.format(pages=text), [{"role": "user", "text": question}])
    try:
        result = json.loads(re.search(r"\{.*\}", reply.text, re.S).group())
    except (AttributeError, ValueError):
        result = {"verdict": "unreadable", "reply": reply.text, "page": None}
    return {**result, "found": [p["page"] for p in found], "seconds": reply.seconds}
