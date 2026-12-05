.PHONY: install test lint format train run

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests

format:
	black src tests

train:
	python -m asl_translator.training.train

run:
	python -m asl_translator --config configs/default.yaml