# First.project[README.md](https://github.com/user-attachments/files/25405673/README.md)
# 🛡️ DriveSafe AI – Telematics-Based Auto Insurance Platform

A full proof-of-concept Usage-Based Insurance (UBI / PHYD) system that:
- Captures driving behaviour via simulated telematics data
- Processes telemetry in near real-time using a stream processor
- Computes driver risk scores using a 5-model ML ensemble
- Dynamically adjusts insurance premiums based on actual driving
- Provides a React dashboard with scoring, trends, and gamification

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Technology Stack](#technology-stack)
3. [Prerequisites](#prerequisites)
4. [Quick Start (Local)](#quick-start-local)
5. [Docker Setup](#docker-setup)
6. [Environment Variables](#environment-variables)
7. [API Reference](#api-reference)
8. [ML Models](#ml-models)
9. [Demo Users](#demo-users)
10. [Evaluation Guide](#evaluation-guide)
11. [File Structure](#file-structure)

---

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│  DATA COLLECTION     │  DATA PROCESSING    │  RISK SCORING ENGINE    │
│  TelematicsGenerator │  StreamProcessor    │  Ridge + RF + XGBoost   │
│  ExternalIntegrator  │  TripProcessor      │  NeuralNet + CoxPH      │
│                      │  StorageService     │  MetaLearner (ensemble) │
└──────────────────────┴─────────────────────┴─────────────────────────┘
                                                          │
┌──────────────────────────────────────────────────────────────────────┐
│  USER LAYER          │  PRICING ENGINE     │  GAMIFICATION           │
│  FastAPI REST API    │  PricingEngine      │  Points, Badges         │
│  React Dashboard     │  DynamicPricing     │  Leaderboard, Levels    │
└──────────────────────┴─────────────────────┴─────────────────────────┘
```

---

## Technology Stack

| Layer | Technology |
|---|---|
| Backend Framework | FastAPI (Python 3.11+) |
| Machine Learning | Scikit-learn, XGBoost, TensorFlow/Keras, lifelines |
| Explainability | SHAP |
| Time-series DB | InfluxDB 2.7 |
| Relational DB | PostgreSQL 15 |
| Cache | Redis 7 |
| Message Queue | RabbitMQ 3.12 |
| Frontend | React 18 + Recharts |
| Infrastructure | Docker + Docker Compose |

---

## Prerequisites

- **Python 3.11+**
- **Node.js 18+**
- **Docker & Docker Compose** (optional but recommended)
- PostgreSQL 15 and InfluxDB 2.7 (if running without Docker)

---

## Quick Start (Local)

### 1. Clone & Install Backend

```bash
git clone <repo-url>
cd telematics-insurance

# Optional: create virtualenv
python -m venv .venv && source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Seed Sample Data

```bash
python bin/seed_data.py --users 5 --days 30
```

This generates 5 demo users with 30 days of synthetic trip histories and
trains the ML models.

### 3. Start the Backend

```bash
bash bin/run_backend.sh
# OR:
uvicorn src.backend.app:app --reload --port 8000
```

The API auto-seeds demo users on startup. Open http://localhost:8000/docs
for interactive API documentation.

### 4. Start the Frontend

```bash
cd src/frontend
npm install
npm start
```

Dashboard available at http://localhost:3000.

---

## Docker Setup

Start all services (Postgres, InfluxDB, Redis, RabbitMQ, Backend, Frontend):

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Frontend | http://localhost:3000 |
| Backend API | http://localhost:8000 |
| API Docs | http://localhost:8000/docs |
| RabbitMQ Management | http://localhost:15672 (telematics/telematicspass) |
| InfluxDB UI | http://localhost:8086 |

---

## Environment Variables

Create a `.env` file in the project root:

```bash
# Database
DATABASE_URL=postgresql+asyncpg://telematics:telematicspass@localhost:5432/telematics

# InfluxDB
INFLUXDB_URL=http://localhost:8086
INFLUXDB_TOKEN=my-super-secret-token
INFLUXDB_ORG=telematics
INFLUXDB_BUCKET=telemetry

# Redis
REDIS_URL=redis://localhost:6379

# RabbitMQ
RABBITMQ_URL=amqp://telematics:telematicspass@localhost:5672/

# Security
SECRET_KEY=change-me-in-production-please

# Models
MODELS_DIR=models/trained
```

---

## API Reference

Base URL: `http://localhost:8000`

### Authentication

```bash
# Login
POST /api/v1/auth/login
Body: { "email": "test@example.com", "password": "password" }
# Returns: { "access_token": "...", "user_id": "..." }

# Use token in all subsequent requests:
Authorization: Bearer <access_token>
```

### Key Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/v1/user/dashboard` | Full dashboard aggregation |
| GET | `/api/v1/trips` | List trips (paginated, filterable) |
| GET | `/api/v1/trips/{trip_id}` | Trip detail with events |
| GET | `/api/v1/score/current` | Current risk score |
| GET | `/api/v1/score/history` | Historical scores |
| POST | `/api/v1/score/recompute` | Force risk score recalculation |
| GET | `/api/v1/premium/current` | Current premium breakdown |
| GET | `/api/v1/premium/projection` | What-if premium scenarios |
| GET | `/api/v1/achievements` | Gamification state |
| GET | `/api/v1/leaderboard` | Top drivers ranking |
| POST | `/api/v1/trips/ingest` | Ingest real-time telemetry |
| POST | `/api/v1/dev/simulate-trips` | Generate synthetic trips (dev) |
| GET | `/api/v1/dev/demo-users` | List available demo accounts |

---

## ML Models

Five models form a stacked ensemble:

| Model | Type | AUC | RMSE | Weight |
|---|---|---|---|---|
| Ridge Regression | Linear | ~0.71 | ~0.085 | ~15% |
| Random Forest | Bagging | ~0.78 | ~0.072 | ~22% |
| XGBoost | Boosting | ~0.82 | ~0.065 | ~35% |
| Neural Network | Deep Learning | ~0.77 | ~0.075 | ~18% |
| Cox Proportional Hazards | Survival Analysis | ~0.68 | ~0.090 | ~10% |

The **MetaLearner** (secondary Ridge regression) is trained on out-of-fold
predictions to learn optimal blending weights.

See `docs/model_selection.md` for full justification and performance analysis.

---

## Demo Users

Three users are seeded automatically on startup:

| Email | Password | Persona | Expected Risk |
|---|---|---|---|
| `test@example.com` | `password` | Safe driver | Low (score ~85+) |
| `aggressive@example.com` | `password` | Aggressive driver | High (score ~40-55) |
| `night@example.com` | `password` | Night driver | Medium (score ~60-75) |

Click **⚡ Simulate** in the dashboard header to generate more trips.

---

## Evaluation Guide

### Verify Data Collection
1. Login and click ⚡ Simulate to generate a week of trips.
2. Check the Trips tab – trips should appear with scores and metrics.

### Verify Risk Scoring
1. Compare `test@example.com` (safe) vs `aggressive@example.com`.
2. The aggressive driver should have risk_tier "high" or "very_high".
3. Visit `/api/v1/score/current` for both users to compare model predictions.

### Validate Pricing
1. Check `/api/v1/premium/current` for each user.
2. The safe driver should have a multiplier < 1.0; aggressive driver > 1.5.
3. View `/api/v1/premium/projection` to see what-if scenarios.

### Test Dynamic Adjustment
1. Use `/api/v1/trips/ingest` to POST telemetry with severe events
   (accel_x < -0.7 for hard braking).
2. Re-run `/api/v1/score/recompute`.
3. Verify premium increases.

### Check Dashboard
1. Score trend line should update after simulating more trips.
2. Achievements should award badges for consecutive safe driving.
3. Leaderboard ranks users by safety score.

---

## File Structure

```
telematics-insurance/
├── src/
│   ├── backend/
│   │   ├── app.py                   # FastAPI app + all routes
│   │   ├── models/
│   │   │   ├── schemas.py           # Pydantic data models
│   │   │   └── db_models.py         # SQLAlchemy ORM
│   │   ├── services/
│   │   │   ├── processing.py        # Stream/trip processors + storage
│   │   │   ├── pricing.py           # Premium calculation
│   │   │   └── gamification.py      # Points, badges, levels
│   │   ├── data_generation/
│   │   │   └── generator.py         # Synthetic data generator
│   │   └── ml/
│   │       └── risk_models.py       # Feature engineering + 5 ML models
│   └── frontend/
│       ├── src/
│       │   ├── App.jsx              # Complete React dashboard
│       │   └── index.js
│       ├── public/
│       │   └── index.html
│       └── package.json
├── models/
│   └── trained/                     # Saved .pkl model files
├── docs/
│   ├── architecture.md
│   ├── api_spec.md
│   └── model_selection.md          # ← Detailed ML justification
├── bin/
│   ├── seed_data.py                 # Data seeding script
│   ├── run_backend.sh
│   └── run_frontend.sh
├── data/
│   └── sample_telemetry.csv        # Sample data (anonymized)
├── docker-compose.yml
├── Dockerfile.backend
├── requirements.txt
└── README.md
```

---

## Notes

- **Simulation vs. Real Hardware**: All telemetry is simulated via
  `TelematicsDataGenerator`. Swap for a real OBD-II SDK or smartphone SDK
  (e.g., Arity, Cambridge Mobile Telematics) in production.
- **Authentication**: The POC uses a simple in-memory token store.
  Production requires proper JWT with python-jose and token refresh.
- **Storage**: The POC uses in-memory dicts in `StorageService`. Production
  wires this to actual PostgreSQL and InfluxDB using the ORM models in
  `db_models.py`.
- **Model Training**: Models train on synthetic data at startup (~30s).
  Production loads pre-trained models from MLflow or S3.
- **Privacy**: In production, GPS traces should be anonymised at ingestion.
  Store location hashes rather than raw coordinates where possible.
