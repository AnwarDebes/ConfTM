PYTHON ?= python3
PYTHONPATH := .

.PHONY: all install test reproduce figures paper clean help

help:
	@echo "Targets:"
	@echo "  install     -- pip install -e ."
	@echo "  test        -- run unit tests (~18s)"
	@echo "  reproduce   -- run all 4 paper experiments (~3 min on CPU)"
	@echo "  figures     -- regenerate paper/figures/*.{png,pdf}"
	@echo "  paper       -- build paper/conftm.pdf"
	@echo "  all         -- reproduce + figures + paper"
	@echo "  clean       -- delete build artefacts"

install:
	pip install -e .

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m pytest -q tests/

reproduce: results/coverage.json results/efficiency.json results/drift.json results/cov_recourse.json

results/coverage.json: experiments/coverage.py conftm/*.py
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) experiments/coverage.py

results/efficiency.json: experiments/efficiency.py conftm/*.py
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) experiments/efficiency.py

results/drift.json: experiments/drift.py conftm/*.py
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) experiments/drift.py

results/cov_recourse.json: experiments/cov_recourse.py conftm/*.py
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) experiments/cov_recourse.py

figures: reproduce
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) scripts/make_figures.py

paper: figures
	cd paper && pdflatex -interaction=nonstopmode conftm.tex \
	  && bibtex conftm \
	  && pdflatex -interaction=nonstopmode conftm.tex \
	  && pdflatex -interaction=nonstopmode conftm.tex

all: paper

clean:
	rm -f paper/*.aux paper/*.log paper/*.bbl paper/*.blg paper/*.out paper/*.toc
	find . -type d -name '__pycache__' -prune -exec rm -rf {} +
	find . -type d -name '.pytest_cache' -prune -exec rm -rf {} +
