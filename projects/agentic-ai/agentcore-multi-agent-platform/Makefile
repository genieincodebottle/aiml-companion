# Thin wrapper over scripts/mas.py (use that directly on Windows without make).
PY ?= python
ARGS ?=

.PHONY: install test synth bootstrap deploy users ingest seed evals chat pause resume status destroy

install:
	$(PY) -m pip install -r requirements-dev.txt

test:
	$(PY) -m pytest -q

synth:
	npx -y aws-cdk@2 synth --quiet

bootstrap deploy users ingest seed evals chat pause resume status destroy:
	$(PY) scripts/mas.py $@ $(ARGS)
