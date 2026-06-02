# Housing Price Prediction API

Production-ready FastAPI service for predicting housing prices from structured housing features. The project includes a training pipeline, model persistence, request validation, structured logging, Docker deployment, and pytest coverage.

## Dataset

The project uses the existing CSV from this workspace:

```text
C:\Users\jp\Documents\pythonFastApi\housing_prices_full_50_rows.csv
```

It was copied into the portable project path:

```text
data/housing.csv
```

Your CSV uses these source column names:

```text
id,square_footage,bedrooms,bathrooms,year_built,lot_size,distance_to_city_center,school_rating,price
```

The training pipeline normalizes the source aliases to the API contract:

```text
square_footage -> square_feet
bedrooms -> bedroom
bathrooms -> bathroom
```

After normalization, the dataset is validated against the required schema and malformed data is rejected.

## Project Structure

```text
housing-price-api/
├── app/
│   ├── api/routes.py
│   ├── core/config.py
│   ├── core/exceptions.py
│   ├── core/logging.py
│   ├── models/schemas.py
│   ├── services/predictor.py
│   ├── model_loader.py
│   └── main.py
├── training/train.py
├── models/
│   ├── model.pkl
│   └── metrics.json
├── data/housing.csv
├── tests/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── pyproject.toml
├── Makefile
└── .env.example
```

## Local Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Train the Model

```bash
python -m training.train --data data/housing.csv --model-dir models
```

The training pipeline:

- Loads CSV
- Normalizes source column aliases
- Validates required columns
- Rejects malformed datasets
- Drops `id`
- Handles missing feature values with median imputation
- Splits train/test at 80/20
- Trains `LinearRegression`
- Evaluates MAE, RMSE, and R2
- Persists `models/model.pkl` and `models/metrics.json`

`models/model.pkl` contains:

- sklearn pipeline model
- feature order
- training metadata

## Run the API

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

## Endpoints

### GET `/health`

```json
{
  "status": "healthy"
}
```

### GET `/model-info`

```bash
curl http://localhost:8000/model-info
```

Example response:

```json
{
  "model": "LinearRegression",
  "coefficients": {},
  "intercept": 0,
  "metrics": {
    "mae": 0,
    "rmse": 0,
    "r2": 0
  }
}
```

### POST `/predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "square_feet": 1800,
    "bedroom": 3,
    "bathroom": 2,
    "year_built": 2005,
    "lot_size": 7000,
    "distance_to_city_center": 4.5,
    "school_rating": 8.2
  }'
```

Example response:

```json
{
  "predicted_price": 298765
}
```

### POST `/predict/batch`

```bash
curl -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '[
    {
      "square_feet": 1800,
      "bedroom": 3,
      "bathroom": 2,
      "year_built": 2005,
      "lot_size": 7000,
      "distance_to_city_center": 4.5,
      "school_rating": 8.2
    }
  ]'
```

Example response:

```json
{
  "predictions": [298765]
}
```

## Validation

Input validation is implemented with Pydantic v2:

```text
square_feet > 0
bedroom > 0
bathroom > 0
year_built 1800-current year
lot_size > 0
distance_to_city_center >= 0
school_rating 0-10
```

Validation failures return HTTP `422`:

```json
{
  "detail": []
}
```

If the model artifact is missing or malformed, prediction endpoints return HTTP `503`.

## API Documentation

Swagger UI:

```text
http://localhost:8000/docs
```

ReDoc:

```text
http://localhost:8000/redoc
```

OpenAPI JSON:

```text
http://localhost:8000/openapi.json
```

Swagger usage:

1. Open `http://localhost:8000/docs`.
2. Expand `POST /predict`.
3. Select `Try it out`.
4. Paste the example payload.
5. Select `Execute`.

## Tests and Quality

```bash
pytest --cov=app --cov=training --cov-report=term-missing --cov-fail-under=80
ruff check .
black .
mypy app training
```

Or:

```bash
make quality
```

## Docker

Build:

```bash
docker build -t housing-api .
```

Run:

```bash
docker run -p 8000:8000 housing-api
```

Docker Compose:

```bash
docker-compose up
```

The Docker image trains the model during build from `data/housing.csv`, then starts:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
