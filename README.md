## Dataset

```text
C:\Users\jp\Documents\pythonFastApi\housing_prices_full_50_rows.csv
```

```text
data/housing.csv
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

```

If the model artifact is missing or malformed, prediction endpoints return HTTP `503`.

## API Documentation

Swagger UI:

```text
http://localhost:8000/docs
```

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
