"""
Core data models for telematics insurance system.
Pydantic models define the data contracts throughout the system.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Optional, List, Dict, Any

from pydantic import BaseModel, Field, field_validator


# ─────────────────────────────────────────────────────────────────────────────
# Enums
# ─────────────────────────────────────────────────────────────────────────────

class DriverProfileType(str, Enum):
    SAFE = "safe"
    AGGRESSIVE = "aggressive"
    DISTRACTED = "distracted"
    NIGHT_DRIVER = "night_driver"
    HIGH_MILEAGE = "high_mileage"


class TripPurpose(str, Enum):
    COMMUTE = "commute"
    LEISURE = "leisure"
    BUSINESS = "business"
    ERRAND = "errand"
    UNKNOWN = "unknown"


class RoadType(str, Enum):
    URBAN = "urban"
    SUBURBAN = "suburban"
    HIGHWAY = "highway"
    RURAL = "rural"
    UNKNOWN = "unknown"


class EventType(str, Enum):
    HARD_BRAKE = "hard_brake"
    RAPID_ACCELERATION = "rapid_acceleration"
    SHARP_TURN = "sharp_turn"
    SPEEDING = "speeding"
    DISTRACTION = "distraction"
    PHONE_USE = "phone_use"


class WeatherCondition(str, Enum):
    CLEAR = "clear"
    RAIN = "rain"
    SNOW = "snow"
    FOG = "fog"
    STORM = "storm"


# ─────────────────────────────────────────────────────────────────────────────
# GPS & Sensor Data
# ─────────────────────────────────────────────────────────────────────────────

class GPSReading(BaseModel):
    """Raw GPS measurement from vehicle device."""
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    altitude: float = Field(default=0.0, description="Altitude in meters")
    speed_kmh: float = Field(..., ge=0, description="Speed in km/h")
    heading: float = Field(..., ge=0, lt=360, description="Compass heading in degrees")
    accuracy_m: float = Field(default=5.0, description="GPS accuracy in meters")


class AccelerometerReading(BaseModel):
    """3-axis accelerometer reading in G-force."""
    x: float = Field(..., description="Longitudinal acceleration (forward/backward)")
    y: float = Field(..., description="Lateral acceleration (left/right)")
    z: float = Field(..., description="Vertical acceleration (up/down)")

    @property
    def magnitude(self) -> float:
        return (self.x**2 + self.y**2 + self.z**2) ** 0.5


class GyroscopeReading(BaseModel):
    """3-axis gyroscope reading in degrees/second."""
    roll: float
    pitch: float
    yaw: float


class OBDData(BaseModel):
    """On-Board Diagnostics II data (optional)."""
    engine_rpm: Optional[float] = None
    throttle_position: Optional[float] = None  # 0–100%
    engine_load: Optional[float] = None         # 0–100%
    coolant_temp: Optional[float] = None        # Celsius
    fuel_level: Optional[float] = None          # 0–100%
    check_engine: bool = False


class EnvironmentalContext(BaseModel):
    """Environmental and contextual data at the measurement point."""
    weather: WeatherCondition = WeatherCondition.CLEAR
    temperature_c: float = 20.0
    visibility_m: float = 10000.0
    road_type: RoadType = RoadType.UNKNOWN
    speed_limit_kmh: Optional[float] = None
    traffic_density: float = Field(default=0.5, ge=0, le=1)  # 0=free flow, 1=gridlock
    is_school_zone: bool = False
    is_work_zone: bool = False


# ─────────────────────────────────────────────────────────────────────────────
# Core Telemetry
# ─────────────────────────────────────────────────────────────────────────────

class TelemetryDataPoint(BaseModel):
    """
    Atomic telematics data point captured at ~1 Hz from vehicle device.
    Contains GPS, motion sensors, optional OBD-II data, and environmental context.
    """
    timestamp: datetime
    device_id: str
    user_id: str
    trip_id: str
    sequence_num: int = 0

    gps: GPSReading
    accelerometer: AccelerometerReading
    gyroscope: Optional[GyroscopeReading] = None
    obd: Optional[OBDData] = None
    environment: EnvironmentalContext = Field(default_factory=EnvironmentalContext)

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}


class DrivingEvent(BaseModel):
    """A detected adverse driving event within a trip."""
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    trip_id: str
    user_id: str
    timestamp: datetime
    event_type: EventType
    severity: float = Field(..., ge=0, le=1, description="0=minor, 1=severe")
    duration_s: float = 0.0
    location: GPSReading
    description: str = ""
    raw_value: Optional[float] = None  # e.g., deceleration in G for hard brake


# ─────────────────────────────────────────────────────────────────────────────
# Trip Models
# ─────────────────────────────────────────────────────────────────────────────

class TripMetrics(BaseModel):
    """Aggregated metrics computed from a completed trip."""
    # Distance & Duration
    distance_km: float = 0.0
    duration_minutes: float = 0.0
    idle_time_minutes: float = 0.0

    # Speed
    avg_speed_kmh: float = 0.0
    max_speed_kmh: float = 0.0
    time_over_limit_pct: float = 0.0  # % of trip over speed limit
    avg_speed_over_limit_kmh: float = 0.0

    # Acceleration / Comfort
    avg_acceleration_g: float = 0.0
    max_acceleration_g: float = 0.0
    avg_deceleration_g: float = 0.0
    max_deceleration_g: float = 0.0
    avg_lateral_g: float = 0.0
    max_lateral_g: float = 0.0
    smoothness_score: float = 1.0  # 0=rough, 1=smooth

    # Driving Events (per 100 km)
    hard_brakes_per_100km: float = 0.0
    rapid_accel_per_100km: float = 0.0
    sharp_turns_per_100km: float = 0.0
    speeding_events_per_100km: float = 0.0

    # Road Type Distribution (%)
    pct_urban: float = 0.0
    pct_suburban: float = 0.0
    pct_highway: float = 0.0
    pct_rural: float = 0.0

    # Context
    is_night: bool = False
    weather: WeatherCondition = WeatherCondition.CLEAR
    trip_score: float = 100.0  # 0–100, higher is better


class TripMetadata(BaseModel):
    """Full metadata for a completed trip."""
    trip_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    user_id: str
    device_id: str

    start_time: datetime
    end_time: Optional[datetime] = None
    purpose: TripPurpose = TripPurpose.UNKNOWN

    start_lat: float = 0.0
    start_lon: float = 0.0
    end_lat: float = 0.0
    end_lon: float = 0.0

    metrics: Optional[TripMetrics] = None
    events: List[DrivingEvent] = Field(default_factory=list)
    telemetry_points: int = 0

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}


# ─────────────────────────────────────────────────────────────────────────────
# Risk Scoring
# ─────────────────────────────────────────────────────────────────────────────

class RiskFeatureVector(BaseModel):
    """Feature vector used as input to risk scoring models."""
    user_id: str
    computed_at: datetime = Field(default_factory=datetime.utcnow)
    lookback_days: int = 30

    # Behavioral features
    avg_speed_excess_kmh: float = 0.0
    speeding_frequency: float = 0.0
    hard_brake_rate: float = 0.0
    rapid_accel_rate: float = 0.0
    sharp_turn_rate: float = 0.0
    avg_smoothness: float = 1.0
    consistency_score: float = 1.0  # variance in driving behaviour

    # Exposure features
    total_distance_km: float = 0.0
    trips_per_week: float = 0.0
    night_driving_pct: float = 0.0
    highway_pct: float = 0.0
    urban_pct: float = 0.0
    bad_weather_pct: float = 0.0
    area_risk_score: float = 0.5  # external crime/accident data

    # Contextual features
    vehicle_safety_rating: float = 3.0  # 1–5
    vehicle_age_years: float = 5.0
    annual_mileage_km: float = 15000.0

    # Historical (driver profile)
    driver_age: int = 35
    years_licensed: int = 10
    prior_claims_3y: int = 0
    prior_violations_3y: int = 0

    def to_array(self) -> List[float]:
        """Convert to numerical array for ML inference."""
        return [
            self.avg_speed_excess_kmh,
            self.speeding_frequency,
            self.hard_brake_rate,
            self.rapid_accel_rate,
            self.sharp_turn_rate,
            self.avg_smoothness,
            self.consistency_score,
            self.total_distance_km,
            self.trips_per_week,
            self.night_driving_pct,
            self.highway_pct,
            self.urban_pct,
            self.bad_weather_pct,
            self.area_risk_score,
            self.vehicle_safety_rating,
            self.vehicle_age_years,
            self.annual_mileage_km,
            float(self.driver_age),
            float(self.years_licensed),
            float(self.prior_claims_3y),
            float(self.prior_violations_3y),
        ]

    @property
    def feature_names(self) -> List[str]:
        return [
            "avg_speed_excess_kmh", "speeding_frequency", "hard_brake_rate",
            "rapid_accel_rate", "sharp_turn_rate", "avg_smoothness",
            "consistency_score", "total_distance_km", "trips_per_week",
            "night_driving_pct", "highway_pct", "urban_pct", "bad_weather_pct",
            "area_risk_score", "vehicle_safety_rating", "vehicle_age_years",
            "annual_mileage_km", "driver_age", "years_licensed",
            "prior_claims_3y", "prior_violations_3y",
        ]


class ModelPrediction(BaseModel):
    """Prediction from a single risk model."""
    model_name: str
    risk_score: float = Field(..., ge=0, le=1)
    confidence: float = Field(default=0.5, ge=0, le=1)
    feature_importances: Optional[Dict[str, float]] = None


class RiskScoreResult(BaseModel):
    """Final ensemble risk score with explanations."""
    user_id: str
    computed_at: datetime = Field(default_factory=datetime.utcnow)
    risk_score: float = Field(..., ge=0, le=1, description="0=very low risk, 1=very high risk")
    risk_tier: str  # "low", "medium", "high", "very_high"

    # Component scores (0–1)
    speed_risk: float = 0.0
    braking_risk: float = 0.0
    acceleration_risk: float = 0.0
    time_risk: float = 0.0
    exposure_risk: float = 0.0

    model_predictions: List[ModelPrediction] = Field(default_factory=list)
    shap_values: Optional[Dict[str, float]] = None
    top_risk_factors: List[str] = Field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Pricing
# ─────────────────────────────────────────────────────────────────────────────

class PremiumBreakdown(BaseModel):
    """Detailed breakdown of how premium is calculated."""
    base_premium: float
    risk_multiplier: float
    usage_adjustment: float
    discount_total: float
    surcharge_total: float
    final_premium: float
    annual_premium: float

    discounts: Dict[str, float] = Field(default_factory=dict)
    surcharges: Dict[str, float] = Field(default_factory=dict)

    currency: str = "USD"
    period_days: int = 30
    computed_at: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────────────────────────────────────
# User & Policy
# ─────────────────────────────────────────────────────────────────────────────

class UserProfile(BaseModel):
    """Telematics insurance policyholder profile."""
    user_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    email: str
    full_name: str
    date_of_birth: str  # ISO date string
    license_number: str
    years_licensed: int

    vehicle_make: str
    vehicle_model: str
    vehicle_year: int
    vehicle_vin: str
    vehicle_safety_rating: float = 3.0

    created_at: datetime = Field(default_factory=datetime.utcnow)
    is_active: bool = True


class Achievement(BaseModel):
    """Gamification achievement/badge."""
    achievement_id: str
    name: str
    description: str
    icon: str
    earned_at: Optional[datetime] = None
    progress: float = Field(default=0.0, ge=0, le=1)
    earned: bool = False


class DashboardData(BaseModel):
    """Aggregated data for the user dashboard."""
    user: UserProfile
    current_risk_score: RiskScoreResult
    current_premium: PremiumBreakdown

    recent_trips: List[TripMetadata]
    score_history: List[Dict[str, Any]]  # [{date, score}, ...]
    achievements: List[Achievement]

    total_trips_30d: int = 0
    total_distance_30d_km: float = 0.0
    savings_vs_traditional: float = 0.0  # Monetary savings
