.PHONY: install dev-up dev-down lint format test test-cov backfill retrain clean

install:
	pip install -e ".[dev]"

dev-up:
	docker compose -f docker/docker-compose.yml up -d db redis

dev-down:
	docker compose -f docker/docker-compose.yml down

dev-logs:
	docker compose -f docker/docker-compose.yml logs -f

migrate:
	docker compose -f docker/docker-compose.yml exec db psql -U signals -d equity_signals -f /docker-entrypoint-initdb.d/001_create_ohlcv_hypertable.sql

lint:
	ruff check src/ tests/
	mypy src/

format:
	black src/ tests/
	ruff check --fix src/ tests/

test:
	pytest tests/ -v

test-cov:
	pytest tests/ --cov=src --cov-report=html --cov-report=term-missing

test-unit:
	pytest tests/unit/ -v

test-integration:
	pytest tests/integration/ -v

backfill:
	python scripts/backfill_historical.py

retrain:
	python scripts/run_retraining.py

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache htmlcov .coverage
