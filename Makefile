PYTHON := .venv/bin/python

.DEFAULT_GOAL := help
.PHONY: help install data test clean

help: ## Show the available commands
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "make %-10s %s\n", $$1, $$2}'

install: ## Create .venv and install the dependencies
	test -d .venv || python3 -m venv .venv
	$(PYTHON) -m pip install -r requirements.txt

data: ## Download the dataset and build data/raw
	$(PYTHON) -m src.data.prepare_raw

test: ## Run the tests
	$(PYTHON) -m pytest

clean: ## Remove Python cache files (keeps .venv and data)
	find . -path ./.venv -prune -o -type d \( -name __pycache__ -o -name .pytest_cache -o -name .ipynb_checkpoints \) -exec rm -rf {} +
