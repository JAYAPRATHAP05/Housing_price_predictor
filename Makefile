.PHONY: install train run test lint format type-check quality docker-build docker-run compose-up

install:
	python -m pip install --upgrade pip
	python -m pip install -r requirements.txt

train:
	python -m training.train --data data/housing.csv --model-dir models

run:
	uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest --cov=app --cov=training --cov-report=term-missing --cov-fail-under=80

lint:
	ruff check .

format:
	black .
	ruff check . --fix

type-check:
	mypy app training

quality: lint type-check test

docker-build:
	docker build -t housing-api .

docker-run:
	docker run --rm -p 8000:8000 housing-api

compose-up:
	docker-compose up
