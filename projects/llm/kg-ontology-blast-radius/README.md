![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![Neo4j](https://img.shields.io/badge/graph-Neo4j%20or%20in--memory-0f9d58.svg)
![LLM](https://img.shields.io/badge/LLM-Gemini%20(optional)-2563eb.svg)
![API](https://img.shields.io/badge/API-FastAPI-009688.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

> **Learn AI/ML interactively at [AI-ML Companion](https://aimlcompanion.ai/)**. This project goes with the blog post [Knowledge graphs and ontologies in practice](https://aimlcompanion.ai/blog/knowledge-graphs-and-ontologies-in-practice-2026), which explains every step.

# Knowledge graph with an ontology, incident blast radius

A database called `orders-db` goes down. Which services break, and who do you inform for each one?

No single document holds that answer. It's spread across a service catalogue, wiki pages and an on-call schedule. This project joins them into a knowledge graph you can query in one step. An ontology, the rules for which things and connections are allowed, keeps the graph clean when an LLM builds it from documents.

## Run it

You need Python 3.10 or newer. No database or API key is needed to start.

```bash
git clone https://github.com/genieincodebottle/aiml-companion.git
cd aiml-companion/projects/llm/kg-ontology-blast-radius
pip install -r requirements.txt
python run.py serve          # open http://localhost:8000
```

The app starts with an in-memory graph and a hand-written sample extraction, so every view works offline.

### Optional, live extraction and Neo4j

Copy `.env.example` to `.env`, then add what you want.

- **Gemini.** Put your key in `GOOGLE_API_KEY` (or `GEMINI_API_KEY`). The app can then extract facts from `data/docs/` live and answer questions in plain English. You can get a free key from [Google AI Studio](https://aistudio.google.com/app/apikey).
- **Neo4j.** Start Docker, run `docker compose up -d`, wait about 30 seconds, then start the app. `.env.example` already holds the matching Neo4j settings. If Neo4j isn't reachable, the app says so and uses the in-memory graph.

The app clears the Neo4j database when it starts and rebuilds it from `data/`, so don't point it at a database that holds your own data. You can browse the graph at http://localhost:7474 (user `neo4j`, password `kgontology123`).

### From the terminal

```bash
python run.py build                  # what happened to each extracted fact, and why
python run.py build --live           # the same, with Gemini extracting the facts
python run.py impact orders-db       # the blast radius on 10 December, with who is on call
python run.py impact orders-db --at 2026-12-03
python -m pytest -q                  # no database or key needed
```

## What the app shows

| View | What you do there |
|---|---|
| Ontology | See the classes and allowed relationships as a graph. Select a relationship to see its domain, range and meaning. |
| Build | Run the five stages one at a time, which are load the catalogue, extract, match names, validate and load the graph. See why each fact was accepted, rejected or sent to review. |
| Review | Approve a name as an alias, or dismiss a fact, and watch the graph update. |
| Blast radius | Select a database or service to see what breaks and who is on call. Move the date to see on-call history. |
| Provenance | Select any edge to see its source document, extraction run and evidence, or undo a whole run. |
| Ask | Ask in plain English and see the generated Cypher checked before it runs. This needs Neo4j and a key. Without them, test the guard with your own queries. |

## The pipeline

```
service catalogue, people, on-call schedule  ->  load first (source of record)
wiki pages and postmortems                   ->  extract with the LLM, limited to the ontology
                                             ->  match names to existing node ids
                                             ->  validate against the ontology
                                             ->  load, each edge tagged with source, run and evidence
names that match nothing, conflicts          ->  review queue
```

| File | What it does |
|---|---|
| `src/ontology.py` | Classes, relationships with domain, range and cardinality, and the source of record for each relationship. Everything else reads this. |
| `src/catalogue.py` | Loads the structured sources in `data/catalogue/`. |
| `src/extract.py` | LLM extraction with a response schema built from the ontology. Without `--live`, it reads `data/sample_extractions.json`. |
| `src/resolve.py` | Matches names. Normalise, then the alias table, then review, always within one type. |
| `src/validate.py` | Checks each fact. It ends accepted, known, review or rejected. |
| `src/store.py` | The graph. `Neo4jStore` (Cypher) and `MemoryStore` (plain Python) with the same methods. |
| `src/ask.py` | Text-to-Cypher and its guard. No write clauses, ontology names only, a row limit, `EXPLAIN` must say read only, then a read transaction with a timeout. |
| `src/pipeline.py` | Runs the stages and the review loop. |
| `src/api.py`, `app/` | The HTTP API and the interactive app. |

## About the sample extraction

`data/sample_extractions.json` is **hand-written**, not recorded model output. It uses the extractor's format and includes typical mistakes, so every check has something to catch.

| Fact as extracted | Result | Why |
|---|---|---|
| `Orders DB` DEPENDS_ON `checkout service` | rejected | DEPENDS_ON must start at a Service |
| `storefront` DEPENDS_ON `checkout-service` | accepted | `storefront` is in the alias table |
| `search service` OWNED_BY `Web team` | review | an old wiki page, and the catalogue says Search |
| INC-2041 AFFECTED `Checkout` (a Service) | review | `checkout` is a team id, and matching never crosses types |
| `legacy-billing` DEPENDS_ON `the same database` | review | not in the catalogue, and the object names nothing |

With a Gemini key, compare it with a real run on the same four documents. In one live run (`gemini-3.5-flash`, 16 December 2026), the model wrote **The storefront**, keeping the article. That name matched nothing, so the blast radius quietly showed 2 of the 3 affected services. `normalise()` now drops a leading article. Check the review queue after every live run, because a fact stuck there is missing from every answer that needs it.

## Try these changes

- Add a `Queue` class that services publish to and read from. Update the ontology, the catalogue and one wiki page, and see which checks fail until all three agree.
- Add a severity to `Incident`, and find the databases with more than one high-severity incident.
- Change the extraction prompt, run it live, then undo the run and compare the graphs.

## Licence

MIT
