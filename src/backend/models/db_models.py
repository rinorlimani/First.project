"""
SQLAlchemy ORM models for PostgreSQL.
Defines relational schema for users, policies, trips, and events.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from sqlalchemy import (
    Column, String, Float, Integer, Boolean, DateTime, ForeignKey,
    JSON, Text, Index, Enum as SAEnum
)
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

Base = declarative_base()


def gen_uuid() -> str:
    return str(uuid.uuid4())


class User(Base):
    """Policyholder / Driver record."""
    __tablename__ = "users"

    user_id = Column(String(36), primary_key=True, default=gen_uuid)
    email = Column(String(255), unique=True, nullable=False, index=True)
    full_name = Column(String(255), nullable=False)
    password_hash = Column(String(255), nullable=False)
    date_of_birth = Column(String(10))  # ISO date
    license_number = Column(String(50), unique=True)
    years_licensed = Column(Integer, default=0)

    vehicle_make = Column(String(100))
    vehicle_model = Column(String(100))
    vehicle_year = Column(Integer)
    vehicle_vin = Column(String(17))
    vehicle_safety_rating = Column(Float, default=3.0)

    driver_profile_type = Column(String(50), default="safe")  # simulation persona
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    # Relationships
    trips = relationship("Trip", back_populates="user", lazy="dynamic")
    policies = relationship("Policy", back_populates="user", lazy="dynamic")
    risk_scores = relationship("RiskScore", back_populates="user", lazy="dynamic")

    def __repr__(self):
        return f"<User(user_id={self.user_id}, email={self.email})>"


class Policy(Base):
    """Insurance policy linked to a user."""
    __tablename__ = "policies"

    policy_id = Column(String(36), primary_key=True, default=gen_uuid)
    user_id = Column(String(36), ForeignKey("users.user_id"), nullable=False, index=True)

    policy_number = Column(String(50), unique=True, nullable=False)
    effective_date = Column(DateTime(timezone=True), nullable=False)
    expiry_date = Column(DateTime(timezone=True), nullable=False)
    status = Column(String(20), default="active")  # active, expired, cancelled

    base_premium = Column(Float, nullable=False)  # Traditional base rate
    current_premium = Column(Float)               # Telematics-adjusted rate
    last_premium_update = Column(DateTime(timezone=True))

    coverage_type = Column(String(50), default="comprehensive")
    deductible = Column(Float, default=500.0)
    liability_limit = Column(Float, default=100000.0)

    created_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), onupdate=func.now())

    user = relationship("User", back_populates="policies")
    premium_history = relationship("PremiumHistory", back_populates="policy", lazy="dynamic")


class Trip(Base):
    """Completed driving trip."""
    __tablename__ = "trips"

    trip_id = Column(String(36), primary_key=True, default=gen_uuid)
    user_id = Column(String(36), ForeignKey("users.user_id"), nullable=False, index=True)
    device_id = Column(String(100), nullable=False)

    start_time = Column(DateTime(timezone=True), nullable=False)
    end_time = Column(DateTime(timezone=True))
    purpose = Column(String(50), default="unknown")

    # Geography
    start_lat = Column(Float)
    start_lon = Column(Float)
    end_lat = Column(Float)
    end_lon = Column(Float)

    # Aggregated metrics (stored as JSON for flexibility)
    metrics = Column(JSON)
    trip_score = Column(Float)  # 0–100

    # Counts
    telemetry_points = Column(Integer, default=0)
    hard_brakes = Column(Integer, default=0)
    rapid_accels = Column(Integer, default=0)
    sharp_turns = Column(Integer, default=0)
    speeding_events = Column(Integer, default=0)

    # Distances and time
    distance_km = Column(Float, default=0.0)
    duration_minutes = Column(Float, default=0.0)
    is_night = Column(Boolean, default=False)
    weather = Column(String(50), default="clear")

    created_at = Column(DateTime(timezone=True), server_default=func.now())

    user = relationship("User", back_populates="trips")
    events = relationship("DrivingEvent", back_populates="trip", lazy="dynamic")

    __table_args__ = (
        Index("idx_trips_user_start", "user_id", "start_time"),
    )


class DrivingEvent(Base):
    """An adverse driving event detected within a trip."""
    __tablename__ = "events"

    event_id = Column(String(36), primary_key=True, default=gen_uuid)
    trip_id = Column(String(36), ForeignKey("trips.trip_id"), nullable=False, index=True)
    user_id = Column(String(36), nullable=False, index=True)

    timestamp = Column(DateTime(timezone=True), nullable=False)
    event_type = Column(String(50), nullable=False)
    severity = Column(Float, nullable=False)  # 0–1
    duration_s = Column(Float, default=0.0)

    latitude = Column(Float)
    longitude = Column(Float)
    speed_kmh = Column(Float)
    raw_value = Column(Float)
    description = Column(Text, default="")

    trip = relationship("Trip", back_populates="events")

    __table_args__ = (
        Index("idx_events_user_time", "user_id", "timestamp"),
    )


class RiskScore(Base):
    """Persisted risk score snapshot for a user."""
    __tablename__ = "risk_scores"

    score_id = Column(String(36), primary_key=True, default=gen_uuid)
    user_id = Column(String(36), ForeignKey("users.user_id"), nullable=False, index=True)

    computed_at = Column(DateTime(timezone=True), server_default=func.now())
    lookback_days = Column(Integer, default=30)

    risk_score = Column(Float, nullable=False)  # 0–1
    risk_tier = Column(String(20))  # low/medium/high/very_high

    speed_risk = Column(Float, default=0.0)
    braking_risk = Column(Float, default=0.0)
    acceleration_risk = Column(Float, default=0.0)
    time_risk = Column(Float, default=0.0)
    exposure_risk = Column(Float, default=0.0)

    feature_vector = Column(JSON)   # Full feature dict for audit
    shap_values = Column(JSON)
    top_risk_factors = Column(JSON)
    model_predictions = Column(JSON)

    user = relationship("User", back_populates="risk_scores")


class PremiumHistory(Base):
    """Audit trail of premium changes for a policy."""
    __tablename__ = "premium_history"

    history_id = Column(String(36), primary_key=True, default=gen_uuid)
    policy_id = Column(String(36), ForeignKey("policies.policy_id"), nullable=False, index=True)
    user_id = Column(String(36), nullable=False)

    effective_date = Column(DateTime(timezone=True), server_default=func.now())
    period_start = Column(DateTime(timezone=True))
    period_end = Column(DateTime(timezone=True))

    base_premium = Column(Float)
    risk_multiplier = Column(Float)
    final_premium = Column(Float)
    annual_premium = Column(Float)

    breakdown = Column(JSON)  # Full PremiumBreakdown JSON
    risk_score = Column(Float)

    policy = relationship("Policy", back_populates="premium_history")


class UserAchievement(Base):
    """Gamification achievements earned by a user."""
    __tablename__ = "user_achievements"

    id = Column(String(36), primary_key=True, default=gen_uuid)
    user_id = Column(String(36), ForeignKey("users.user_id"), nullable=False, index=True)

    achievement_id = Column(String(100), nullable=False)
    earned_at = Column(DateTime(timezone=True), server_default=func.now())
    progress = Column(Float, default=1.0)
