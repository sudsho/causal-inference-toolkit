.PHONY: help install smoke test lint fmt run docker-build docker-run clean

help:
	@echo "Targets:"
	@echo "  install      install runtime + dev deps in current env"
	@echo "  smoke        run the offline identify->estimate->refute smoke"
	@echo "  test         run pytest"
	@echo "  lint         run ruff"
	@echo "  fmt          run ruff --fix"
	@echo "  run          start uvicorn locally on :8000"
	@echo "  docker-build build the api image"
	@echo "  docker-run   docker compose up"
	@echo "  clean        drop caches"

install:
	pip install -r requirements.txt
	pip install ruff

smoke:
	python examples/smoke.py

test:
	pytest -q --maxfail=1

lint:
	ruff check src/ tests/

fmt:
	ruff check --fix src/ tests/
	ruff format src/ tests/

run:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

docker-build:
	docker build -f deploy/Dockerfile -t causal-inference-toolkit:dev .

docker-run:
	docker compose up --build

clean:
	rm -rf __pycache__ .pytest_cache .ruff_cache .coverage htmlcov build dist *.egg-info
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
