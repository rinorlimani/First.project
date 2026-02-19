"""
Data Processing Services
========================
TelematicsStreamProcessor  – real-time per-point processing
TripProcessor              – batch processing on completed trips
StorageService             – abstraction over PostgreSQL / InfluxDB
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from collections import deque
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any, Deque

import numpy as np

from src.backend.models.schemas import (
    TelemetryDataPoint, TripMetadata, TripMetrics, DrivingEvent,
    EventType, RoadType, WeatherCondition,
)

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants for event detection thresholds
# ─────────────────────────────────────────────────────────────────────────────

HARD_BRAKE_THRESHOLD_G = 0.35
RAPID_ACCEL_THRESHOLD_G = 0.30
SHARP_TURN_THRESHOLD_G = 0.30
SPEEDING_THRESHOLD_KMH = 10.0   # km/h above speed limit


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


# ─────────────────────────────────────────────────────────────────────────────
# Real-time Stream Processor
# ─────────────────────────────────────────────────────────────────────────────

class TelematicsStreamProcessor:
    """
    Processes a stream of TelemetryDataPoints in near real-time.
    Maintains a rolling window per device for feature extraction and anomaly detection.

    In production this would consume from Kafka / RabbitMQ.
    For the POC, process_telemetry_batch() is called directly.
    """

    WINDOW_SIZE = 30  # Seconds of rolling history

    def __init__(self, storage: Optional["StorageService"] = None):
        self.storage = storage
        # Rolling window: device_id → deque of recent points
        self._windows: Dict[str, Deque[TelemetryDataPoint]] = {}
        self._alerts: List[Dict] = []

    async def process_telemetry_batch(
        self, batch: List[TelemetryDataPoint]
    ) -> Dict[str, Any]:
        """
        Process a batch of telemetry points (up to several seconds of data).

        Steps:
        1. Validate & clean each point.
        2. Update the rolling window.
        3. Extract real-time features.
        4. Detect anomalies.
        5. Optionally store processed points.

        Returns a summary dict with detected events and metrics.
        """
        if not batch:
            return {"processed": 0, "events": []}

        valid_points = [p for p in batch if self._validate(p)]
        cleaned = [self._clean_point(p) for p in valid_points]

        events: List[DrivingEvent] = []
        for i, point in enumerate(cleaned):
            device_id = point.device_id
            window = self._windows.setdefault(device_id, deque(maxlen=self.WINDOW_SIZE))
            window.append(point)

            # Extract instantaneous features
            features = self._extract_real_time_features(point, window)

            # Detect anomalies
            new_events = self._detect_anomalies(point, features)
            events.extend(new_events)

        if self.storage:
            await self.storage.store_telemetry_batch(cleaned)
            for e in events:
                await self.storage.store_event(e)

        if events:
            logger.info(f"Detected {len(events)} real-time events in batch of {len(cleaned)}.")

        return {
            "processed": len(cleaned),
            "skipped": len(batch) - len(valid_points),
            "events": [e.dict() for e in events],
            "alerts": [a for a in self._alerts[-10:]],
        }

    # ── Validation & Cleaning ────────────────────────────────────────────────

    def _validate(self, point: TelemetryDataPoint) -> bool:
        """Basic sanity checks on raw telemetry."""
        try:
            assert -90 <= point.gps.latitude <= 90
            assert -180 <= point.gps.longitude <= 180
            assert 0 <= point.gps.speed_kmh <= 300
            assert abs(point.accelerometer.x) <= 3.0
            assert abs(point.accelerometer.y) <= 3.0
            return True
        except (AssertionError, AttributeError):
            return False

    def _clean_point(self, point: TelemetryDataPoint) -> TelemetryDataPoint:
        """Clip sensor values to physical plausible ranges."""
        point.gps.speed_kmh = _clamp(point.gps.speed_kmh, 0, 250)
        point.accelerometer.x = _clamp(point.accelerometer.x, -3, 3)
        point.accelerometer.y = _clamp(point.accelerometer.y, -3, 3)
        point.accelerometer.z = _clamp(point.accelerometer.z, -2, 5)
        return point

    # ── Feature Extraction ───────────────────────────────────────────────────

    def _extract_real_time_features(
        self,
        point: TelemetryDataPoint,
        window: Deque[TelemetryDataPoint],
    ) -> Dict[str, float]:
        """Compute instantaneous driving features from the current window."""
        speeds = [p.gps.speed_kmh for p in window]
        accels = [p.accelerometer.x for p in window]
        lat_accels = [abs(p.accelerometer.y) for p in window]

        # Jerk: rate of change of acceleration (m/s³)
        jerk = 0.0
        if len(accels) >= 2:
            jerk = abs(accels[-1] - accels[-2]) * 9.81  # convert G/s → m/s³

        # Speed vs. limit
        speed_limit = point.environment.speed_limit_kmh or 60.0
        speed_excess = max(0, point.gps.speed_kmh - speed_limit)

        # Following distance proxy: high brake + high speed = likely tailgating
        following_risk = (abs(min(0, accels[-1])) * point.gps.speed_kmh) / 100.0

        return {
            "instantaneous_speed": point.gps.speed_kmh,
            "instantaneous_accel_lon_g": point.accelerometer.x,
            "instantaneous_accel_lat_g": point.accelerometer.y,
            "jerk_ms3": jerk,
            "speed_excess_kmh": speed_excess,
            "following_risk": following_risk,
            "avg_lat_g_window": float(np.mean(lat_accels)) if lat_accels else 0,
        }

    def _detect_anomalies(
        self,
        point: TelemetryDataPoint,
        features: Dict[str, float],
    ) -> List[DrivingEvent]:
        """Flag severe driving events from real-time features."""
        events = []
        accel_x = features["instantaneous_accel_lon_g"]
        accel_y = features["instantaneous_accel_lat_g"]

        if accel_x < -HARD_BRAKE_THRESHOLD_G:
            events.append(DrivingEvent(
                trip_id=point.trip_id,
                user_id=point.user_id,
                timestamp=point.timestamp,
                event_type=EventType.HARD_BRAKE,
                severity=_clamp(abs(accel_x) / 0.8, 0, 1),
                location=point.gps,
                raw_value=abs(accel_x),
                description=f"Hard brake: {abs(accel_x):.2f}G",
            ))
        elif accel_x > RAPID_ACCEL_THRESHOLD_G:
            events.append(DrivingEvent(
                trip_id=point.trip_id,
                user_id=point.user_id,
                timestamp=point.timestamp,
                event_type=EventType.RAPID_ACCELERATION,
                severity=_clamp(accel_x / 0.6, 0, 1),
                location=point.gps,
                raw_value=accel_x,
                description=f"Rapid acceleration: {accel_x:.2f}G",
            ))

        if abs(accel_y) > SHARP_TURN_THRESHOLD_G:
            events.append(DrivingEvent(
                trip_id=point.trip_id,
                user_id=point.user_id,
                timestamp=point.timestamp,
                event_type=EventType.SHARP_TURN,
                severity=_clamp(abs(accel_y) / 0.6, 0, 1),
                location=point.gps,
                raw_value=abs(accel_y),
                description=f"Sharp turn: {abs(accel_y):.2f}G lateral",
            ))

        if features["speed_excess_kmh"] > SPEEDING_THRESHOLD_KMH:
            events.append(DrivingEvent(
                trip_id=point.trip_id,
                user_id=point.user_id,
                timestamp=point.timestamp,
                event_type=EventType.SPEEDING,
                severity=_clamp(features["speed_excess_kmh"] / 50, 0, 1),
                location=point.gps,
                raw_value=features["speed_excess_kmh"],
                description=f"Speeding: {features['speed_excess_kmh']:.1f} km/h over limit",
            ))

        return events


# ─────────────────────────────────────────────────────────────────────────────
# Trip Processor (Batch)
# ─────────────────────────────────────────────────────────────────────────────

class TripProcessor:
    """
    Processes a completed trip: segments road types, extracts driving events,
    calculates aggregated trip metrics, and computes a trip score.
    """

    SPEED_THRESHOLDS = {
        RoadType.URBAN: (0, 60),
        RoadType.SUBURBAN: (50, 80),
        RoadType.HIGHWAY: (80, 160),
    }

    def process_completed_trip(self, trip: TripMetadata) -> TripMetadata:
        """
        Full pipeline for a completed trip.
        In a production system this would read from InfluxDB.
        For POC, operates on embedded telemetry data.
        """
        if trip.metrics is None:
            trip.metrics = TripMetrics()

        # Enhance existing metrics with additional processing
        trip.metrics = self._compute_road_segments(trip)
        trip.events = self._filter_and_dedupe_events(trip.events)

        logger.info(
            f"Processed trip {trip.trip_id}: "
            f"{trip.metrics.distance_km:.1f} km, "
            f"score={trip.metrics.trip_score:.0f}"
        )
        return trip

    def _compute_road_segments(self, trip: TripMetadata) -> TripMetrics:
        """Classify portions of the trip by road type."""
        metrics = trip.metrics
        if not metrics:
            return TripMetrics()

        # Already set by generator; refine slightly for realism
        # In production: compare GPS trace against road network API
        if metrics.max_speed_kmh > 90:
            metrics.pct_highway = min(100, metrics.pct_highway + 10)
            metrics.pct_urban = max(0, metrics.pct_urban - 10)

        return metrics

    def _filter_and_dedupe_events(
        self, events: List[DrivingEvent], min_gap_s: float = 3.0
    ) -> List[DrivingEvent]:
        """
        Remove duplicate events of the same type within a time window.
        Prevents counting a single hard brake as multiple events.
        """
        if not events:
            return events

        events_sorted = sorted(events, key=lambda e: (e.event_type, e.timestamp))
        filtered: List[DrivingEvent] = []
        last_by_type: Dict[str, datetime] = {}

        for event in events_sorted:
            key = event.event_type
            last = last_by_type.get(key)
            if last is None or (event.timestamp - last).total_seconds() >= min_gap_s:
                filtered.append(event)
                last_by_type[key] = event.timestamp

        return filtered

    def segment_trip(self, trip: TripMetadata) -> Dict[str, float]:
        """Return road type distribution percentages."""
        if not trip.metrics:
            return {}
        return {
            "urban": trip.metrics.pct_urban,
            "suburban": trip.metrics.pct_suburban,
            "highway": trip.metrics.pct_highway,
            "rural": trip.metrics.pct_rural,
        }

    def extract_driving_events(self, trip: TripMetadata) -> List[DrivingEvent]:
        return trip.events

    def calculate_trip_metrics(self, trip: TripMetadata) -> TripMetrics:
        return trip.metrics or TripMetrics()


# ─────────────────────────────────────────────────────────────────────────────
# Storage Service (Abstraction Layer)
# ─────────────────────────────────────────────────────────────────────────────

class StorageService:
    """
    Thin abstraction over PostgreSQL (via SQLAlchemy) and InfluxDB.
    For the POC, uses in-memory stores; swap for real DB in production.
    """

    def __init__(self):
        # In-memory stores for POC
        self._telemetry: List[Dict] = []
        self._trips: Dict[str, Dict] = {}
        self._events: List[Dict] = []
        self._risk_scores: Dict[str, List[Dict]] = {}
        self._users: Dict[str, Dict] = {}
        self._policies: Dict[str, Dict] = {}
        self._premium_history: Dict[str, List[Dict]] = {}
        self._achievements: Dict[str, List[Dict]] = {}

    # ── Telemetry (InfluxDB) ─────────────────────────────────────────────────

    async def store_telemetry_batch(self, points: List[TelemetryDataPoint]) -> None:
        """Write telemetry to InfluxDB time-series store."""
        for p in points:
            self._telemetry.append({
                "measurement": "telemetry",
                "tags": {"user_id": p.user_id, "device_id": p.device_id, "trip_id": p.trip_id},
                "time": p.timestamp.isoformat(),
                "fields": {
                    "speed": p.gps.speed_kmh,
                    "lat": p.gps.latitude,
                    "lon": p.gps.longitude,
                    "accel_x": p.accelerometer.x,
                    "accel_y": p.accelerometer.y,
                    "accel_z": p.accelerometer.z,
                },
            })

    # ── Trips & Events (PostgreSQL) ──────────────────────────────────────────

    async def save_trip(self, trip: TripMetadata) -> None:
        self._trips[trip.trip_id] = trip.dict()

    async def get_trip(self, trip_id: str) -> Optional[Dict]:
        return self._trips.get(trip_id)

    async def get_user_trips(
        self,
        user_id: str,
        limit: int = 20,
        offset: int = 0,
        since: Optional[datetime] = None,
    ) -> List[Dict]:
        trips = [
            t for t in self._trips.values()
            if t["user_id"] == user_id
        ]
        if since:
            trips = [t for t in trips if t.get("start_time") and t["start_time"] >= since.isoformat()]
        trips.sort(key=lambda t: t.get("start_time", ""), reverse=True)
        return trips[offset:offset + limit]

    async def store_event(self, event: DrivingEvent) -> None:
        self._events.append(event.dict())

    async def get_user_events(self, user_id: str, days: int = 30) -> List[Dict]:
        cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()
        return [
            e for e in self._events
            if e["user_id"] == user_id and str(e.get("timestamp", "")) >= cutoff
        ]

    # ── Users & Policies ─────────────────────────────────────────────────────

    async def save_user(self, user: Dict) -> None:
        self._users[user["user_id"]] = user

    async def get_user(self, user_id: str) -> Optional[Dict]:
        return self._users.get(user_id)

    async def get_user_by_email(self, email: str) -> Optional[Dict]:
        return next((u for u in self._users.values() if u.get("email") == email), None)

    async def save_policy(self, policy: Dict) -> None:
        self._policies[policy["policy_id"]] = policy

    async def get_user_policy(self, user_id: str) -> Optional[Dict]:
        return next((p for p in self._policies.values() if p.get("user_id") == user_id), None)

    # ── Risk Scores ──────────────────────────────────────────────────────────

    async def save_risk_score(self, user_id: str, score: Dict) -> None:
        if user_id not in self._risk_scores:
            self._risk_scores[user_id] = []
        self._risk_scores[user_id].append(score)

    async def get_latest_risk_score(self, user_id: str) -> Optional[Dict]:
        scores = self._risk_scores.get(user_id, [])
        return scores[-1] if scores else None

    async def get_risk_score_history(self, user_id: str, days: int = 90) -> List[Dict]:
        cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()
        scores = [
            s for s in self._risk_scores.get(user_id, [])
            if s.get("computed_at", "") >= cutoff
        ]
        return sorted(scores, key=lambda s: s.get("computed_at", ""))

    # ── Premium History ───────────────────────────────────────────────────────

    async def save_premium(self, user_id: str, premium: Dict) -> None:
        if user_id not in self._premium_history:
            self._premium_history[user_id] = []
        self._premium_history[user_id].append(premium)

    async def get_latest_premium(self, user_id: str) -> Optional[Dict]:
        history = self._premium_history.get(user_id, [])
        return history[-1] if history else None

    # ── Achievements ──────────────────────────────────────────────────────────

    async def save_achievement(self, user_id: str, achievement: Dict) -> None:
        if user_id not in self._achievements:
            self._achievements[user_id] = []
        self._achievements[user_id].append(achievement)

    async def get_user_achievements(self, user_id: str) -> List[Dict]:
        return self._achievements.get(user_id, [])

    # ── Leaderboard ──────────────────────────────────────────────────────────

    async def get_leaderboard(self, limit: int = 10) -> List[Dict]:
        """Return top drivers by lowest risk score."""
        entries = []
        for user_id, scores in self._risk_scores.items():
            if not scores:
                continue
            latest = scores[-1]
            user = self._users.get(user_id, {})
            entries.append({
                "user_id": user_id,
                "display_name": user.get("full_name", "Anonymous"),
                "risk_score": latest.get("risk_score", 0.5),
                "trip_count": len([t for t in self._trips.values() if t.get("user_id") == user_id]),
            })
        entries.sort(key=lambda e: e["risk_score"])
        # Add rank
        for i, e in enumerate(entries[:limit]):
            e["rank"] = i + 1
        return entries[:limit]
