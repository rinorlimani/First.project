#!/usr/bin/env python3
"""
seed_data.py
============
Populate the telematics database with synthetic users, trips, risk scores,
and premium calculations for demonstration purposes.

Usage:
    python bin/seed_data.py [--users 5] [--days 30]
"""
from __future__ import annotations

import asyncio
import argparse
import sys
import os
import uuid

# Ensure src/ is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.backend.data_generation.generator import TelematicsDataGenerator
from src.backend.services.processing import StorageService, TripProcessor
from src.backend.services.pricing import PricingEngine
from src.backend.services.gamification import GamificationEngine
from src.backend.ml.risk_models import (
    RiskScoringService, MetaLearner, generate_synthetic_training_data
)


DEMO_PERSONAS = [
    ("alice.safe@example.com", "Alice Chen", "safe"),
    ("bob.aggressive@example.com", "Bob Martinez", "aggressive"),
    ("carol.distracted@example.com", "Carol Johnson", "distracted"),
    ("david.night@example.com", "David Kim", "night_driver"),
    ("eve.mileage@example.com", "Eve Thompson", "high_mileage"),
]


async def seed(n_users: int, days: int):
    print("=" * 60)
    print("DriveSafe AI – Data Seeder")
    print("=" * 60)

    # Services
    storage = StorageService()
    processor = TripProcessor()
    pricing = PricingEngine(base_rate=150.0)
    gamification = GamificationEngine()
    generator = TelematicsDataGenerator(seed=42)

    # Train models
    print("\n[1/4] Training ML models on synthetic data…")
    meta = MetaLearner()
    X, y = generate_synthetic_training_data(n_samples=1500)
    metrics = meta.train(X, y)
    print(f"  → Model AUCs: { {k: round(v, 3) for k, v in metrics.items()} }")
    scorer = RiskScoringService(meta_learner=meta)

    # Seed users
    print(f"\n[2/4] Creating {n_users} demo users…")
    personas = DEMO_PERSONAS[:n_users]

    for email, name, persona in personas:
        user_id = str(uuid.uuid4())
        user = {
            "user_id": user_id,
            "email": email,
            "full_name": name,
            "password_hash": "password",
            "date_of_birth": "1990-03-20",
            "license_number": f"LIC-{user_id[:8].upper()}",
            "years_licensed": 12,
            "vehicle_make": "Honda",
            "vehicle_model": "Accord",
            "vehicle_year": 2020,
            "vehicle_vin": f"VIN{user_id[:13].upper()}",
            "vehicle_safety_rating": 4.2,
            "driver_profile_type": persona,
            "annual_mileage_km": 15000,
            "prior_claims_3y": 1 if persona == "aggressive" else 0,
            "prior_violations_3y": 2 if persona == "aggressive" else 0,
        }
        await storage.save_user(user)
        print(f"  ✓ {name} ({persona}): {email}")

    # Generate trips
    print(f"\n[3/4] Generating {days} days of trips per user…")
    for email, name, persona in personas:
        user = await storage.get_user_by_email(email)
        if not user:
            continue
        user_id = user["user_id"]

        trips = generator.generate_driver_profile(persona, days=days, user_id=user_id)
        for trip in trips:
            processed = processor.process_completed_trip(trip)
            await storage.save_trip(processed)

        trip_dicts = [t.dict() for t in trips]

        # Risk score
        score = scorer.score_user(user_id, trip_dicts, user)
        await storage.save_risk_score(user_id, score)

        # Premium
        premium = pricing.calculate_premium(user_id, score["risk_score"], score.get("features", {}))
        await storage.save_premium(user_id, premium)

        # Gamification
        progress = gamification.evaluate_user_progress(user_id, trip_dicts, [])
        for badge in progress.get("new_badges", []):
            await storage.save_achievement(user_id, badge)

        safe_score = round((1 - score["risk_score"]) * 100)
        print(
            f"  ✓ {name}: {len(trips)} trips | "
            f"Safety Score: {safe_score}/100 | "
            f"Risk: {score['risk_tier']} | "
            f"Premium: ${premium['final_premium']:.2f}/mo"
        )

    print("\n[4/4] Seeding complete!")
    print("\nDemo Credentials (all use password: 'password'):")
    print("-" * 50)
    for email, name, persona in personas:
        print(f"  {email}  →  {persona}")

    print("\nStart the backend:")
    print("  uvicorn src.backend.app:app --reload --port 8000")
    print("\nAPI Docs:")
    print("  http://localhost:8000/docs")


def main():
    parser = argparse.ArgumentParser(description="Seed demo data for DriveSafe AI.")
    parser.add_argument("--users", type=int, default=5, help="Number of demo users (max 5)")
    parser.add_argument("--days", type=int, default=30, help="Days of trip history to generate")
    args = parser.parse_args()

    n_users = max(1, min(args.users, len(DEMO_PERSONAS)))
    asyncio.run(seed(n_users, args.days))


if __name__ == "__main__":
    main()
