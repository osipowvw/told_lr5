.PHONY: install mongo run run-local test clean

install:
	python3 -m venv .venv
	. .venv/bin/activate && pip install -r requirements.txt

mongo:
	docker compose up -d

run:
	python -m src.main run --source api --storage mongo

run-local:
	python -m src.main run --source fallback --storage json

test:
	pytest -q

clean:
	rm -rf outputs/*.png outputs/*.json outputs/json_store .pytest_cache
