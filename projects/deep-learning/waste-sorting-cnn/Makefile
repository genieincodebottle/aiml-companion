# The same steps as run.py, for people who like make. Windows users can call run.py directly.
PYTHON ?= python

.PHONY: install check data train evaluate all test notebook clean

install:
	$(PYTHON) -m pip install -r requirements.txt
check data evaluate all test:
	$(PYTHON) run.py $@
train:
	$(PYTHON) run.py train plain
	$(PYTHON) run.py train augmented
notebook:
	$(PYTHON) notebooks/_build_notebook.py
clean:
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	rm -rf .pytest_cache
