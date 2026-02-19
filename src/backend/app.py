"""
FastAPI Application – Telematics Insurance Platform
====================================================
Provides REST API endpoints for the user dashboard,
trip management, risk scoring, and premium calculation.

Run with:  uvicorn src.backend.app:app --reload --port 8000
Docs at:   http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import os
import uuid
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Depends, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.backend.services.processing import StorageService, TripProcessor
from src.backend.services.pricing import PricingEngine, DynamicPricing
from src.backend.services.gamification import GamificationEngine
from src.backend.ml.risk_models import RiskScoringService, MetaLearner, generate_synthetic_training_data
from src.backend.data_generation.generator import TelematicsDataGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# App Initialization
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Telematics Insurance API",
    description="Usage-Based Insurance platform powered by driving behavior analytics.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Dependency Injection (singletons for POC) ─────────────────────────────────

storage = StorageService()
trip_processor = TripProcessor()
pricing_engine = PricingEngine(base_rate=150.0)
dynamic_pricing = DynamicPricing(pricing_engine)
gamification = GamificationEngine()
generator = TelematicsDataGenerator(seed=42)

# Train the risk model on startup (in production: load from MLflow / S3)
_meta_learner = MetaLearner()

@app.on_event("startup")
async def _startup():
    """Bootstrap models and seed demo data."""
    logger.info("Training risk models on synthetic data…")
    X, y = generate_synthetic_training_data(n_samples=1500)
    try:
        _meta_learner.train(X, y)
        logger.info("Risk models trained successfully.")
    except Exception as e:
        logger.warning(f"Model training failed (will use defaults): {e}")

    await _seed_demo_users()


async def _seed_demo_users():
    """Create a set of demo users with synthetic trip histories."""
    personas = [
        ("test@example.com", "Test Driver", "safe", "password"),
        ("aggressive@example.com", "Alex Aggressive", "aggressive", "password"),
        ("night@example.com", "Nina Night", "night_driver", "password"),
    ]

    for email, name, persona, pw in personas:
        existing = await storage.get_user_by_email(email)
        if existing:
            continue

        user_id = str(uuid.uuid4())
        user = {
            "user_id": user_id,
            "email": email,
            "full_name": name,
            "password_hash": pw,  # plaintext for POC only!
            "date_of_birth": "1990-06-15",
            "license_number": f"LIC-{user_id[:8].upper()}",
            "years_licensed": 12,
            "vehicle_make": "Toyota",
            "vehicle_model": "Camry",
            "vehicle_year": 2019,
            "vehicle_vin": f"VIN{user_id[:13].upper()}",
            "vehicle_safety_rating": 4.5,
            "driver_profile_type": persona,
            "annual_mileage_km": 18000,
            "prior_claims_3y": 0,
            "prior_violations_3y": 1 if persona == "aggressive" else 0,
        }
        await storage.save_user(user)

        # Generate 30 days of trips
        trips = generator.generate_driver_profile(persona, days=30, user_id=user_id)
        for trip in trips:
            processed = trip_processor.process_completed_trip(trip)
            await storage.save_trip(processed)

        # Compute risk score
        scorer = RiskScoringService(meta_learner=_meta_learner)
        trip_dicts = [t.dict() for t in trips]
        score = scorer.score_user(user_id, trip_dicts, user)
        await storage.save_risk_score(user_id, score)

        # Compute premium
        premium = pricing_engine.calculate_premium(
            user_id, score["risk_score"], score.get("features", {}),
        )
        await storage.save_premium(user_id, premium)

        # Gamification
        ach_ids = [a["achievement_id"] for a in await storage.get_user_achievements(user_id)]
        progress = gamification.evaluate_user_progress(user_id, trip_dicts, ach_ids)
        for badge in progress.get("new_badges", []):
            await storage.save_achievement(user_id, badge)

        policy_id = str(uuid.uuid4())
        await storage.save_policy({
            "policy_id": policy_id,
            "user_id": user_id,
            "policy_number": f"POL-{policy_id[:8].upper()}",
            "effective_date": datetime.utcnow().isoformat(),
            "expiry_date": (datetime.utcnow() + timedelta(days=365)).isoformat(),
            "status": "active",
            "base_premium": 150.0,
            "current_premium": premium["final_premium"],
        })

    logger.info("Demo users seeded.")


def get_scorer() -> RiskScoringService:
    return RiskScoringService(meta_learner=_meta_learner)


# ─────────────────────────────────────────────────────────────────────────────
# Request / Response Models
# ─────────────────────────────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    email: str
    password: str


class TelemetryBatchRequest(BaseModel):
    points: List[Dict[str, Any]]


class TripFeedbackRequest(BaseModel):
    trip_id: str
    user_comment: str
    agree_with_score: bool


# ─────────────────────────────────────────────────────────────────────────────
# Auth (Simulated JWT for POC)
# ─────────────────────────────────────────────────────────────────────────────

_active_tokens: Dict[str, str] = {}  # token → user_id


async def get_current_user(authorization: str = "") -> Dict:
    """Simple token-based auth for POC. In production: use python-jose JWT."""
    token = authorization.replace("Bearer ", "").strip()
    user_id = _active_tokens.get(token)
    if not user_id:
        raise HTTPException(status_code=401, detail="Not authenticated")
    user = await storage.get_user(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    return user


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}


# ── Authentication ─────────────────────────────────────────────────────────

@app.post("/api/v1/auth/login")
async def login(req: LoginRequest):
    """
    Authenticate a user and return a session token.
    Demo credentials: test@example.com / password
    """
    user = await storage.get_user_by_email(req.email)
    if not user or user.get("password_hash") != req.password:
        raise HTTPException(status_code=401, detail="Invalid credentials")

    token = str(uuid.uuid4())
    _active_tokens[token] = user["user_id"]

    return {
        "access_token": token,
        "token_type": "bearer",
        "user_id": user["user_id"],
        "full_name": user["full_name"],
    }


@app.post("/api/v1/auth/logout")
async def logout(authorization: str = ""):
    token = authorization.replace("Bearer ", "").strip()
    _active_tokens.pop(token, None)
    return {"message": "Logged out"}


# ── User Profile ────────────────────────────────────────────────────────────

@app.get("/api/v1/user/profile")
async def get_profile(authorization: str = ""):
    user = await get_current_user(authorization)
    return {k: v for k, v in user.items() if k != "password_hash"}


@app.put("/api/v1/user/profile")
async def update_profile(updates: Dict[str, Any], authorization: str = ""):
    user = await get_current_user(authorization)
    updates.pop("password_hash", None)
    updates.pop("user_id", None)
    user.update(updates)
    await storage.save_user(user)
    return {"message": "Profile updated"}


# ── Dashboard ──────────────────────────────────────────────────────────────

@app.get("/api/v1/user/dashboard")
async def get_dashboard(authorization: str = ""):
    """
    Aggregate data for the main dashboard:
    recent trips, current risk score, current premium, achievements.
    """
    user = await get_current_user(authorization)
    user_id = user["user_id"]

    recent_trips = await storage.get_user_trips(user_id, limit=10)
    score = await storage.get_latest_risk_score(user_id)
    premium = await storage.get_latest_premium(user_id)
    score_history = await storage.get_risk_score_history(user_id, days=90)
    achievements = await storage.get_user_achievements(user_id)
    policy = await storage.get_user_policy(user_id)

    # Compute 30-day stats
    month_trips = await storage.get_user_trips(
        user_id, limit=500, since=datetime.utcnow() - timedelta(days=30)
    )
    total_km_30d = sum(t.get("metrics", {}).get("distance_km", 0) for t in month_trips if t.get("metrics"))

    traditional_premium = 150.0  # What they'd pay without telematics
    savings = round((traditional_premium - (premium["final_premium"] if premium else traditional_premium)), 2)

    return {
        "user": {k: v for k, v in user.items() if k != "password_hash"},
        "policy": policy,
        "current_risk_score": score,
        "current_premium": premium,
        "recent_trips": recent_trips[:5],
        "score_history": [
            {"date": s["computed_at"][:10], "score": round((1 - s["risk_score"]) * 100, 1)}
            for s in score_history
        ],
        "achievements": achievements,
        "stats": {
            "total_trips_30d": len(month_trips),
            "total_distance_30d_km": round(total_km_30d, 1),
            "savings_vs_traditional": max(0, savings),
            "trips_this_week": len([
                t for t in month_trips
                if t.get("start_time", "") >= (datetime.utcnow() - timedelta(days=7)).isoformat()
            ]),
        },
    }


# ── Trips ─────────────────────────────────────────────────────────────────

@app.get("/api/v1/trips")
async def list_trips(
    authorization: str = "",
    limit: int = Query(20, le=100),
    offset: int = Query(0),
    days: int = Query(30),
):
    user = await get_current_user(authorization)
    trips = await storage.get_user_trips(
        user["user_id"],
        limit=limit,
        offset=offset,
        since=datetime.utcnow() - timedelta(days=days),
    )
    return {"trips": trips, "total": len(trips)}


@app.get("/api/v1/trips/{trip_id}")
async def get_trip_detail(trip_id: str, authorization: str = ""):
    user = await get_current_user(authorization)
    trip = await storage.get_trip(trip_id)
    if not trip or trip.get("user_id") != user["user_id"]:
        raise HTTPException(status_code=404, detail="Trip not found")
    return trip


@app.post("/api/v1/trips/ingest")
async def ingest_telemetry(req: TelemetryBatchRequest, authorization: str = ""):
    """Ingest a batch of real-time telemetry points."""
    from src.backend.models.schemas import TelemetryDataPoint
    from src.backend.services.processing import TelematicsStreamProcessor
    user = await get_current_user(authorization)

    points = []
    for p in req.points:
        try:
            points.append(TelemetryDataPoint(**p))
        except Exception:
            pass

    processor = TelematicsStreamProcessor(storage=storage)
    result = await processor.process_telemetry_batch(points)
    return result


# ── Risk Score ─────────────────────────────────────────────────────────────

@app.get("/api/v1/score/current")
async def get_current_score(authorization: str = ""):
    user = await get_current_user(authorization)
    score = await storage.get_latest_risk_score(user["user_id"])
    if not score:
        raise HTTPException(status_code=404, detail="No score computed yet")
    return score


@app.get("/api/v1/score/history")
async def get_score_history(authorization: str = "", days: int = Query(90)):
    user = await get_current_user(authorization)
    history = await storage.get_risk_score_history(user["user_id"], days=days)
    return {
        "history": [
            {
                "date": s["computed_at"][:10],
                "risk_score": s["risk_score"],
                "safe_score": round((1 - s["risk_score"]) * 100, 1),
                "risk_tier": s.get("risk_tier", "medium"),
            }
            for s in history
        ]
    }


@app.post("/api/v1/score/recompute")
async def recompute_score(
    authorization: str = "",
    scorer: RiskScoringService = Depends(get_scorer),
):
    """Force recomputation of risk score from latest trip data."""
    user = await get_current_user(authorization)
    user_id = user["user_id"]
    trips = await storage.get_user_trips(user_id, limit=500)
    score = scorer.score_user(user_id, trips, user)
    await storage.save_risk_score(user_id, score)

    # Also update premium
    premium = pricing_engine.calculate_premium(user_id, score["risk_score"], score.get("features", {}))
    await storage.save_premium(user_id, premium)

    return {"score": score, "premium": premium}


# ── Premium ────────────────────────────────────────────────────────────────

@app.get("/api/v1/premium/current")
async def get_current_premium(authorization: str = ""):
    user = await get_current_user(authorization)
    premium = await storage.get_latest_premium(user["user_id"])
    if not premium:
        raise HTTPException(status_code=404, detail="No premium computed yet")
    return premium


@app.get("/api/v1/premium/projection")
async def get_premium_projection(authorization: str = ""):
    """Show what-if premium scenarios under different driving improvements."""
    user = await get_current_user(authorization)
    score = await storage.get_latest_risk_score(user["user_id"])
    if not score:
        raise HTTPException(status_code=404, detail="No score available")

    projections = pricing_engine.project_premium_scenarios(
        features=score.get("features", {}),
        base_risk_score=score["risk_score"],
    )
    return {"projections": projections}


# ── Feedback ───────────────────────────────────────────────────────────────

@app.post("/api/v1/feedback/trip/{trip_id}")
async def submit_trip_feedback(
    trip_id: str,
    feedback: TripFeedbackRequest,
    authorization: str = "",
):
    user = await get_current_user(authorization)
    trip = await storage.get_trip(trip_id)
    if not trip or trip.get("user_id") != user["user_id"]:
        raise HTTPException(status_code=404, detail="Trip not found")

    # Store feedback (extend storage as needed for production)
    logger.info(f"Feedback for trip {trip_id}: {feedback.dict()}")
    return {"message": "Feedback recorded. Thank you!"}


# ── Gamification & Leaderboard ─────────────────────────────────────────────

@app.get("/api/v1/achievements")
async def get_achievements(authorization: str = ""):
    user = await get_current_user(authorization)
    user_id = user["user_id"]
    trips = await storage.get_user_trips(user_id, limit=500)
    earned_ids = [a["achievement_id"] for a in await storage.get_user_achievements(user_id)]
    progress = gamification.evaluate_user_progress(user_id, trips, earned_ids)
    return progress


@app.get("/api/v1/leaderboard")
async def get_leaderboard(authorization: str = "", limit: int = Query(10)):
    """Top drivers by safety score. Requires login to view."""
    await get_current_user(authorization)
    board = await storage.get_leaderboard(limit=limit)
    return {"leaderboard": board}


# ── Simulation Endpoints (Demo / Dev only) ────────────────────────────────

@app.post("/api/v1/dev/simulate-trips")
async def simulate_trips(
    authorization: str = "",
    days: int = Query(7, le=90),
    scorer: RiskScoringService = Depends(get_scorer),
):
    """
    Generate and process additional synthetic trips for the current user.
    Useful for demo purposes.
    """
    user = await get_current_user(authorization)
    user_id = user["user_id"]
    persona = user.get("driver_profile_type", "safe")

    new_trips = generator.generate_driver_profile(persona, days=days, user_id=user_id)
    for trip in new_trips:
        processed = trip_processor.process_completed_trip(trip)
        await storage.save_trip(processed)

    all_trips = await storage.get_user_trips(user_id, limit=500)
    score = scorer.score_user(user_id, all_trips, user)
    await storage.save_risk_score(user_id, score)

    premium = pricing_engine.calculate_premium(user_id, score["risk_score"], score.get("features", {}))
    await storage.save_premium(user_id, premium)

    return {
        "message": f"Generated {len(new_trips)} trips.",
        "new_risk_score": score["risk_score"],
        "new_premium": premium["final_premium"],
    }


@app.get("/api/v1/dev/demo-users")
async def list_demo_users():
    """List available demo accounts for testing."""
    return {
        "demo_users": [
            {"email": "test@example.com", "password": "password", "persona": "safe"},
            {"email": "aggressive@example.com", "password": "password", "persona": "aggressive"},
            {"email": "night@example.com", "password": "password", "persona": "night_driver"},
        ]
    }
