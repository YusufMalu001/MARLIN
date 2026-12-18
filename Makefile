.PHONY: setup test lint

VENV := .venv
PYTHON := $(VENV)/bin/python

setup:
	@if command -v uv >/dev/null 2>&1; then \
		uv venv $(VENV); \
		uv pip install -e ".[dev]" --python $(PYTHON); \
	else \
		python3 -m venv $(VENV); \
		$(PYTHON) -m pip install --upgrade pip; \
		$(PYTHON) -m pip install -e ".[dev]"; \
	fi

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
