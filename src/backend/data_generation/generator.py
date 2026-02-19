"""
TelematicsDataGenerator
=======================
Produces synthetic, realistic telematics data for multiple driver personas.
Simulates full trip telemetry including GPS traces, accelerometer data,
driving events, and environmental context.

Personas modelled
-----------------
safe          – smooth driving, low event rates, respects speed limits
aggressive    – high speed, hard braking, rapid acceleration
distracted    – erratic lateral movements, frequent minor events
night_driver  – drives mostly at night, higher weather exposure
high_mileage  – very high weekly distance, mostly highway
"""
from __future__ import annotations

import math
import random
import uuid
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple

import numpy as np

from src.backend.models.schemas import (
    TelemetryDataPoint, GPSReading, AccelerometerReading, GyroscopeReading,
    OBDData, EnvironmentalContext, TripMetadata, TripMetrics, DrivingEvent,
    DriverProfileType, TripPurpose, RoadType, EventType, WeatherCondition,
)


# ─────────────────────────────────────────────────────────────────────────────
# Driver Persona Configurations
# ─────────────────────────────────────────────────────────────────────────────

PERSONA_CONFIGS: Dict[str, Dict] = {
    DriverProfileType.SAFE: {
        "speed_limit_excess_kmh_mean": -2,   # usually under limit
        "speed_limit_excess_kmh_std": 5,
        "hard_brake_prob_per_km": 0.003,
        "rapid_accel_prob_per_km": 0.002,
        "sharp_turn_prob_per_km": 0.005,
        "lateral_g_mean": 0.05,
        "lateral_g_std": 0.02,
        "smoothness": 0.92,
        "night_driving_pct": 0.10,
        "trips_per_week": 7,
        "daily_km_mean": 30,
        "daily_km_std": 10,
        "highway_pct": 0.30,
    },
    DriverProfileType.AGGRESSIVE: {
        "speed_limit_excess_kmh_mean": 18,
        "speed_limit_excess_kmh_std": 12,
        "hard_brake_prob_per_km": 0.04,
        "rapid_accel_prob_per_km": 0.05,
        "sharp_turn_prob_per_km": 0.02,
        "lateral_g_mean": 0.18,
        "lateral_g_std": 0.08,
        "smoothness": 0.45,
        "night_driving_pct": 0.25,
        "trips_per_week": 12,
        "daily_km_mean": 55,
        "daily_km_std": 25,
        "highway_pct": 0.50,
    },
    DriverProfileType.DISTRACTED: {
        "speed_limit_excess_kmh_mean": 5,
        "speed_limit_excess_kmh_std": 10,
        "hard_brake_prob_per_km": 0.025,
        "rapid_accel_prob_per_km": 0.015,
        "sharp_turn_prob_per_km": 0.035,
        "lateral_g_mean": 0.14,
        "lateral_g_std": 0.07,
        "smoothness": 0.55,
        "night_driving_pct": 0.15,
        "trips_per_week": 9,
        "daily_km_mean": 35,
        "daily_km_std": 15,
        "highway_pct": 0.25,
    },
    DriverProfileType.NIGHT_DRIVER: {
        "speed_limit_excess_kmh_mean": 8,
        "speed_limit_excess_kmh_std": 8,
        "hard_brake_prob_per_km": 0.015,
        "rapid_accel_prob_per_km": 0.012,
        "sharp_turn_prob_per_km": 0.010,
        "lateral_g_mean": 0.09,
        "lateral_g_std": 0.04,
        "smoothness": 0.70,
        "night_driving_pct": 0.65,
        "trips_per_week": 8,
        "daily_km_mean": 40,
        "daily_km_std": 20,
        "highway_pct": 0.45,
    },
    DriverProfileType.HIGH_MILEAGE: {
        "speed_limit_excess_kmh_mean": 10,
        "speed_limit_excess_kmh_std": 7,
        "hard_brake_prob_per_km": 0.008,
        "rapid_accel_prob_per_km": 0.007,
        "sharp_turn_prob_per_km": 0.004,
        "lateral_g_mean": 0.07,
        "lateral_g_std": 0.03,
        "smoothness": 0.78,
        "night_driving_pct": 0.20,
        "trips_per_week": 18,
        "daily_km_mean": 120,
        "daily_km_std": 40,
        "highway_pct": 0.70,
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────────────────────────────────────

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance between two GPS points in km."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compass bearing (degrees) from point 1 → point 2."""
    dlon = math.radians(lon2 - lon1)
    lat1r, lat2r = math.radians(lat1), math.radians(lat2)
    x = math.sin(dlon) * math.cos(lat2r)
    y = math.cos(lat1r) * math.sin(lat2r) - math.sin(lat1r) * math.cos(lat2r) * math.cos(dlon)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


# ─────────────────────────────────────────────────────────────────────────────
# Main Generator Class
# ─────────────────────────────────────────────────────────────────────────────

class TelematicsDataGenerator:
    """
    Generates synthetic telematics data for testing and development.

    Usage
    -----
    gen = TelematicsDataGenerator(seed=42)
    trips = gen.generate_driver_profile("aggressive", days=30)
    """

    SAMPLE_ROUTES = [
        # (name, waypoints as lat/lon list)
        ("City Commute",    [(40.7128, -74.0060), (40.7282, -73.9942), (40.7484, -73.9967)]),
        ("Highway Run",     [(40.7128, -74.0060), (40.7648, -73.9342), (40.8448, -73.8567)]),
        ("Suburban Loop",   [(40.7128, -74.0060), (40.6892, -74.0445), (40.6642, -73.9867)]),
        ("Night Downtown",  [(40.7580, -73.9855), (40.7614, -73.9776), (40.7488, -73.9856)]),
    ]

    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)
        self._device_counter = 0

    # ──────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────

    def generate_driver_profile(
        self,
        profile_type: str,
        days: int = 30,
        user_id: Optional[str] = None,
    ) -> List[TripMetadata]:
        """
        Generate a full history of trips for a driver persona.

        Parameters
        ----------
        profile_type : str
            One of the DriverProfileType values.
        days : int
            Number of days of history to generate.
        user_id : str, optional
            If provided, use this user ID; otherwise generate a new UUID.

        Returns
        -------
        List[TripMetadata]
            Ordered list of completed trips, newest last.
        """
        if profile_type not in PERSONA_CONFIGS:
            raise ValueError(f"Unknown profile_type: {profile_type}")

        user_id = user_id or str(uuid.uuid4())
        config = PERSONA_CONFIGS[profile_type]
        trips: List[TripMetadata] = []

        base_date = datetime.utcnow() - timedelta(days=days)
        trips_per_week = config["trips_per_week"]

        for day_offset in range(days):
            current_date = base_date + timedelta(days=day_offset)
            # Decide how many trips on this day (Poisson-distributed)
            n_trips_today = np.random.poisson(trips_per_week / 7)

            for _ in range(n_trips_today):
                # Pick time of day based on night_driving_pct
                if random.random() < config["night_driving_pct"]:
                    hour = random.choice([22, 23, 0, 1, 2, 3, 4, 5])
                else:
                    hour = random.choice([7, 8, 9, 12, 13, 17, 18, 19, 20])
                minute = random.randint(0, 59)
                trip_start = current_date.replace(hour=hour, minute=minute, second=0)

                purpose = random.choice(list(TripPurpose))
                trip = self.generate_trip(
                    profile_type=profile_type,
                    user_id=user_id,
                    trip_start=trip_start,
                    trip_purpose=purpose,
                )
                trips.append(trip)

        # Sort chronologically
        trips.sort(key=lambda t: t.start_time)
        return trips

    def generate_trip(
        self,
        profile_type: str,
        user_id: str,
        trip_start: Optional[datetime] = None,
        trip_purpose: TripPurpose = TripPurpose.COMMUTE,
    ) -> TripMetadata:
        """
        Generate a single realistic trip with full telemetry.

        Returns TripMetadata with computed metrics and embedded driving events.
        """
        config = PERSONA_CONFIGS[profile_type]
        trip_id = str(uuid.uuid4())
        device_id = f"dev_{user_id[:8]}"
        trip_start = trip_start or datetime.utcnow()

        # Choose a random route and interpolate waypoints
        route_name, waypoints = random.choice(self.SAMPLE_ROUTES)
        target_km = abs(np.random.normal(
            config["daily_km_mean"] / config["trips_per_week"] * 7,
            config["daily_km_std"] / 2,
        ))
        target_km = _clamp(target_km, 2.0, 200.0)

        # Determine road context
        is_night = trip_start.hour < 6 or trip_start.hour >= 22
        weather = self._sample_weather(is_night)
        highway_trip = random.random() < config["highway_pct"]
        speed_limit = 100.0 if highway_trip else 50.0

        # Generate telemetry sequence
        telemetry: List[TelemetryDataPoint] = []
        events: List[DrivingEvent] = []
        current_time = trip_start
        current_lat, current_lon = waypoints[0]
        current_speed = 0.0
        total_distance = 0.0
        sequence_num = 0

        # Target speed based on road and persona
        target_speed_base = speed_limit + np.random.normal(
            config["speed_limit_excess_kmh_mean"],
            config["speed_limit_excess_kmh_std"],
        )
        target_speed_base = _clamp(target_speed_base, 0, 160)

        prev_speed = 0.0
        prev_accel = 0.0

        # Walk forward at 1-second intervals until distance target reached
        while total_distance < target_km:
            # Smoothly vary speed (simulate real driving rhythm)
            speed_noise = np.random.normal(0, 4)
            current_speed = _clamp(
                0.7 * current_speed + 0.3 * target_speed_base + speed_noise,
                0, 180,
            )

            # Compute acceleration (m/s²) → convert to G
            delta_speed_ms = (current_speed - prev_speed) / 3.6
            accel_ms2 = delta_speed_ms  # per second
            accel_g = accel_ms2 / 9.81

            # Lateral G (cornering simulation)
            lat_g = np.random.normal(config["lateral_g_mean"], config["lateral_g_std"])
            lat_g = _clamp(abs(lat_g), 0, 1.5) * random.choice([-1, 1])

            # Vertical G (road surface noise)
            vert_g = 1.0 + np.random.normal(0, 0.03)

            # Update position (simplified: move in a rough direction)
            distance_this_second_km = current_speed / 3600.0
            total_distance += distance_this_second_km

            # Drift lat/lon slightly each step
            heading = np.random.normal(90, 15)  # eastward with noise
            current_lat += math.cos(math.radians(heading)) * distance_this_second_km / 111.0
            current_lon += math.sin(math.radians(heading)) * distance_this_second_km / (111.0 * math.cos(math.radians(current_lat)))

            point = TelemetryDataPoint(
                timestamp=current_time,
                device_id=device_id,
                user_id=user_id,
                trip_id=trip_id,
                sequence_num=sequence_num,
                gps=GPSReading(
                    latitude=_clamp(current_lat, -89.9, 89.9),
                    longitude=_clamp(current_lon, -179.9, 179.9),
                    altitude=abs(np.random.normal(50, 10)),
                    speed_kmh=current_speed,
                    heading=heading % 360,
                ),
                accelerometer=AccelerometerReading(
                    x=accel_g,
                    y=lat_g,
                    z=vert_g,
                ),
                gyroscope=GyroscopeReading(
                    roll=np.random.normal(0, 1),
                    pitch=np.random.normal(0, 1),
                    yaw=np.random.normal(0, 2),
                ),
                environment=EnvironmentalContext(
                    weather=weather,
                    road_type=RoadType.HIGHWAY if highway_trip else RoadType.URBAN,
                    speed_limit_kmh=speed_limit,
                    is_night=is_night,
                    traffic_density=np.random.uniform(0.1, 0.7),
                ),
            )
            telemetry.append(point)

            # ── Event Detection ──────────────────────────────────
            # Hard Brake
            if accel_g < -0.35 and random.random() < config["hard_brake_prob_per_km"] * distance_this_second_km * 1000:
                severity = _clamp(abs(accel_g) / 0.8, 0, 1)
                events.append(DrivingEvent(
                    trip_id=trip_id, user_id=user_id,
                    timestamp=current_time, event_type=EventType.HARD_BRAKE,
                    severity=severity, location=point.gps,
                    raw_value=abs(accel_g),
                    description=f"Hard brake: {abs(accel_g):.2f}G",
                ))
            # Rapid Acceleration
            elif accel_g > 0.30 and random.random() < config["rapid_accel_prob_per_km"] * distance_this_second_km * 1000:
                severity = _clamp(accel_g / 0.6, 0, 1)
                events.append(DrivingEvent(
                    trip_id=trip_id, user_id=user_id,
                    timestamp=current_time, event_type=EventType.RAPID_ACCELERATION,
                    severity=severity, location=point.gps,
                    raw_value=accel_g,
                    description=f"Rapid acceleration: {accel_g:.2f}G",
                ))
            # Sharp Turn
            if abs(lat_g) > 0.30 and random.random() < config["sharp_turn_prob_per_km"] * distance_this_second_km * 1000:
                severity = _clamp(abs(lat_g) / 0.6, 0, 1)
                events.append(DrivingEvent(
                    trip_id=trip_id, user_id=user_id,
                    timestamp=current_time, event_type=EventType.SHARP_TURN,
                    severity=severity, location=point.gps,
                    raw_value=abs(lat_g),
                    description=f"Sharp turn: {abs(lat_g):.2f}G lateral",
                ))

            prev_speed = current_speed
            prev_accel = accel_g
            current_time += timedelta(seconds=1)
            sequence_num += 1

        # Inject anomalies for aggressive drivers
        if profile_type == DriverProfileType.AGGRESSIVE and random.random() < 0.3:
            events = self.inject_anomalies(events, trip_id, user_id, EventType.HARD_BRAKE)

        duration_minutes = (current_time - trip_start).total_seconds() / 60.0

        # Build metrics
        speeds = [p.gps.speed_kmh for p in telemetry]
        accels_lon = [p.accelerometer.x for p in telemetry]
        accels_lat = [p.accelerometer.y for p in telemetry]

        decels = [a for a in accels_lon if a < 0]
        accels_pos = [a for a in accels_lon if a > 0]

        dist_nonzero = max(total_distance, 0.001)
        events_per_100 = lambda n: (n / dist_nonzero) * 100

        hard_brakes = sum(1 for e in events if e.event_type == EventType.HARD_BRAKE)
        rapid_accels = sum(1 for e in events if e.event_type == EventType.RAPID_ACCELERATION)
        sharp_turns = sum(1 for e in events if e.event_type == EventType.SHARP_TURN)

        # Trip score: start at 100 and deduct
        trip_score = 100.0
        trip_score -= min(30, hard_brakes * 5)
        trip_score -= min(20, rapid_accels * 3)
        trip_score -= min(15, sharp_turns * 2)
        trip_score -= min(20, max(0, np.mean(speeds) - speed_limit) * 0.8)
        trip_score = _clamp(trip_score, 0, 100)

        metrics = TripMetrics(
            distance_km=round(total_distance, 2),
            duration_minutes=round(duration_minutes, 1),
            avg_speed_kmh=round(float(np.mean(speeds)) if speeds else 0, 1),
            max_speed_kmh=round(float(np.max(speeds)) if speeds else 0, 1),
            time_over_limit_pct=round(float(np.mean([s > speed_limit for s in speeds])) * 100, 1),
            avg_acceleration_g=round(float(np.mean(accels_pos)) if accels_pos else 0, 3),
            max_acceleration_g=round(float(np.max(accels_pos)) if accels_pos else 0, 3),
            avg_deceleration_g=round(float(np.mean([abs(d) for d in decels])) if decels else 0, 3),
            max_deceleration_g=round(float(np.max([abs(d) for d in decels])) if decels else 0, 3),
            avg_lateral_g=round(float(np.mean([abs(a) for a in accels_lat])), 3),
            max_lateral_g=round(float(np.max([abs(a) for a in accels_lat])), 3),
            smoothness_score=round(_clamp(1 - float(np.std(accels_lon)) * 2, 0, 1), 2),
            hard_brakes_per_100km=round(events_per_100(hard_brakes), 2),
            rapid_accel_per_100km=round(events_per_100(rapid_accels), 2),
            sharp_turns_per_100km=round(events_per_100(sharp_turns), 2),
            pct_highway=config["highway_pct"] * 100,
            pct_urban=(1 - config["highway_pct"]) * 80,
            pct_suburban=(1 - config["highway_pct"]) * 20,
            is_night=is_night,
            weather=weather,
            trip_score=round(trip_score, 1),
        )

        return TripMetadata(
            trip_id=trip_id,
            user_id=user_id,
            device_id=device_id,
            start_time=trip_start,
            end_time=current_time,
            purpose=trip_purpose,
            start_lat=waypoints[0][0],
            start_lon=waypoints[0][1],
            end_lat=_clamp(current_lat, -89.9, 89.9),
            end_lon=_clamp(current_lon, -179.9, 179.9),
            metrics=metrics,
            events=events,
            telemetry_points=len(telemetry),
        )

    def inject_anomalies(
        self,
        events: List[DrivingEvent],
        trip_id: str,
        user_id: str,
        anomaly_type: EventType,
        count: int = 3,
    ) -> List[DrivingEvent]:
        """
        Inject additional severe anomaly events into an event list.
        Useful for stress-testing the scoring model.
        """
        for _ in range(count):
            events.append(DrivingEvent(
                trip_id=trip_id,
                user_id=user_id,
                timestamp=datetime.utcnow(),
                event_type=anomaly_type,
                severity=random.uniform(0.8, 1.0),
                location=GPSReading(
                    latitude=40.7128 + random.uniform(-0.1, 0.1),
                    longitude=-74.0060 + random.uniform(-0.1, 0.1),
                    speed_kmh=random.uniform(80, 140),
                    heading=random.uniform(0, 360),
                ),
                raw_value=random.uniform(0.5, 0.9),
                description=f"Injected anomaly: {anomaly_type.value}",
            ))
        return events

    def add_environmental_context(
        self,
        trip_data: TripMetadata,
        weather_override: Optional[WeatherCondition] = None,
    ) -> TripMetadata:
        """
        Enrich trip metrics with external environmental factors.
        In production this would call real APIs; here we simulate.
        """
        if trip_data.metrics:
            if weather_override:
                trip_data.metrics.weather = weather_override
        return trip_data

    # ──────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────

    @staticmethod
    def _sample_weather(is_night: bool) -> WeatherCondition:
        weights = [0.6, 0.2, 0.08, 0.08, 0.04]
        if is_night:
            weights = [0.5, 0.25, 0.08, 0.12, 0.05]
        return random.choices(list(WeatherCondition), weights=weights)[0]


# ─────────────────────────────────────────────────────────────────────────────
# External Data Integrator
# ─────────────────────────────────────────────────────────────────────────────

class ExternalDataIntegrator:
    """
    Fetches (or simulates) external risk factor data such as crime rates,
    historical accident data, weather, and road characteristics.
    """

    def get_area_risk_score(self, lat: float, lon: float) -> float:
        """
        Returns a location-based risk score [0, 1].
        In production: query crime/accident APIs. Here: spatial hash simulation.
        """
        # Deterministic pseudo-random based on location
        h = hash(f"{lat:.2f},{lon:.2f}") % 1000 / 1000.0
        return round(_clamp(0.2 + h * 0.6, 0, 1), 2)

    def get_speed_limit(self, lat: float, lon: float, road_type: RoadType) -> float:
        """Return simulated speed limit for location."""
        limits = {
            RoadType.HIGHWAY: 100.0,
            RoadType.SUBURBAN: 60.0,
            RoadType.URBAN: 50.0,
            RoadType.RURAL: 80.0,
            RoadType.UNKNOWN: 60.0,
        }
        return limits[road_type]

    def get_current_weather(self, lat: float, lon: float) -> WeatherCondition:
        """Simulated weather lookup."""
        return random.choices(
            list(WeatherCondition),
            weights=[0.55, 0.25, 0.08, 0.07, 0.05],
        )[0]

    def get_traffic_density(self, lat: float, lon: float, hour: int) -> float:
        """Simulated traffic density [0=free, 1=gridlock]."""
        peak = 1 if hour in range(7, 10) or hour in range(16, 19) else 0
        return _clamp(np.random.normal(0.3 + 0.3 * peak, 0.1), 0, 1)
