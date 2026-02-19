"""
Pricing Engine
==============
Translates a driver risk score into a monthly insurance premium.

Premium calculation flow:
  base_premium
    × risk_multiplier          (from risk score)
    × usage_adjustment         (mileage, night %, highway %)
    - discounts                (safe driver, low mileage, enrollment, multi-policy)
    + surcharges               (high risk, recent violations/accidents)
  = final_premium

Dynamic pricing also allows temporary real-time adjustments for
extreme driving behavior detected mid-trip.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Dict, Optional, List, Any

CURRENCY = "USD"


# ─────────────────────────────────────────────────────────────────────────────
# Pricing Engine
# ─────────────────────────────────────────────────────────────────────────────

class PricingEngine:
    """
    Computes a monthly insurance premium given a risk score and feature vector.

    Parameters
    ----------
    base_rate : float
        Monthly base premium before any adjustments (e.g., $150).
    """

    # Risk score → multiplier mapping points (piecewise linear interpolation)
    RISK_MULTIPLIER_CURVE = [
        (0.00, 0.50),   # Excellent driver
        (0.10, 0.60),
        (0.25, 0.80),
        (0.40, 1.00),   # Neutral / average
        (0.55, 1.25),
        (0.70, 1.60),
        (0.85, 2.10),
        (1.00, 2.50),   # Very high risk
    ]

    def __init__(self, base_rate: float = 150.0):
        self.base_rate = base_rate

    # ── Public API ───────────────────────────────────────────────────────────

    def calculate_premium(
        self,
        user_id: str,
        risk_score: float,
        features: Dict[str, float],
        period_days: int = 30,
    ) -> Dict[str, Any]:
        """
        Compute a full premium breakdown for a policyholder.

        Parameters
        ----------
        user_id : str
        risk_score : float – ensemble model output [0, 1]
        features : dict – feature vector from FeatureEngineer
        period_days : int – billing period length

        Returns
        -------
        dict matching PremiumBreakdown schema.
        """
        base = self.base_rate
        multiplier = self.risk_to_multiplier(risk_score)
        usage_adj = self.calculate_usage_adjustment(features)
        discounts = self.calculate_discounts(risk_score, features)
        surcharges = self.calculate_surcharges(risk_score, features)

        discount_total = sum(discounts.values())
        surcharge_total = sum(surcharges.values())

        # Compute adjusted premium
        adjusted = base * multiplier * usage_adj
        final = max(0.0, adjusted - discount_total + surcharge_total)
        annual = final * (365 / max(period_days, 1))

        return {
            "user_id": user_id,
            "base_premium": round(base, 2),
            "risk_multiplier": round(multiplier, 4),
            "usage_adjustment": round(usage_adj, 4),
            "discount_total": round(discount_total, 2),
            "surcharge_total": round(surcharge_total, 2),
            "final_premium": round(final, 2),
            "annual_premium": round(annual, 2),
            "discounts": {k: round(v, 2) for k, v in discounts.items()},
            "surcharges": {k: round(v, 2) for k, v in surcharges.items()},
            "currency": CURRENCY,
            "period_days": period_days,
            "computed_at": datetime.utcnow().isoformat(),
        }

    def risk_to_multiplier(self, risk_score: float) -> float:
        """
        Map a risk score [0, 1] to a premium multiplier via piecewise linear
        interpolation of the RISK_MULTIPLIER_CURVE.
        """
        curve = self.RISK_MULTIPLIER_CURVE
        risk_score = max(0.0, min(1.0, risk_score))

        for i in range(len(curve) - 1):
            x0, y0 = curve[i]
            x1, y1 = curve[i + 1]
            if x0 <= risk_score <= x1:
                t = (risk_score - x0) / (x1 - x0)
                return y0 + t * (y1 - y0)

        return curve[-1][1]

    def calculate_usage_adjustment(self, features: Dict[str, float]) -> float:
        """
        Adjust premium based on actual vehicle usage patterns.
        Low mileage and highway driving reduce risk; night/urban driving increases it.
        Returns a multiplier around 1.0.
        """
        adj = 1.0

        # Mileage factor: 15,000 km/yr is baseline
        annual_km = features.get("annual_mileage_km", 15000)
        mileage_factor = math.log(max(annual_km, 1000) / 15000) * 0.08 + 1.0
        adj *= max(0.70, min(1.40, mileage_factor))

        # Night driving premium
        night_pct = features.get("night_driving_pct", 0.0)
        adj *= 1.0 + night_pct * 0.15  # up to +15% for all-night driving

        # Highway vs. urban premium (urban = more claims frequency)
        urban_pct = features.get("urban_pct", 0.5)
        adj *= 1.0 + urban_pct * 0.08

        # Bad weather exposure
        bad_weather = features.get("bad_weather_pct", 0.0)
        adj *= 1.0 + bad_weather * 0.12

        return round(adj, 4)

    def calculate_discounts(
        self,
        risk_score: float,
        features: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Compute applicable discounts in dollar amounts.
        """
        discounts: Dict[str, float] = {}

        # Telematics enrollment discount (for sharing data at all)
        discounts["telematics_enrollment"] = self.base_rate * 0.05

        # Safe driver discount (risk_score < 0.30)
        if risk_score < 0.30:
            severity = 1 - risk_score / 0.30  # 0→full discount
            discounts["safe_driver"] = self.base_rate * 0.12 * severity

        # Low mileage discount (<8,000 km/yr)
        if features.get("annual_mileage_km", 99999) < 8000:
            discounts["low_mileage"] = self.base_rate * 0.10

        # Multi-policy placeholder (could be checked against CRM)
        discounts["multi_policy"] = self.base_rate * 0.03

        # Smooth driving bonus (smoothness_score > 0.85)
        if features.get("avg_smoothness", 0) > 0.85:
            discounts["smooth_driver"] = self.base_rate * 0.04

        # Experienced driver (> 15 years licensed)
        if features.get("years_licensed", 0) > 15:
            discounts["experienced_driver"] = self.base_rate * 0.03

        return discounts

    def calculate_surcharges(
        self,
        risk_score: float,
        features: Dict[str, float],
    ) -> Dict[str, float]:
        """
        Compute applicable surcharges in dollar amounts.
        """
        surcharges: Dict[str, float] = {}

        # High risk surcharge
        if risk_score > 0.70:
            excess = (risk_score - 0.70) / 0.30
            surcharges["high_risk"] = self.base_rate * 0.25 * excess

        # Prior claims surcharge
        claims = features.get("prior_claims_3y", 0)
        if claims > 0:
            surcharges["prior_claims"] = self.base_rate * 0.10 * min(claims, 3)

        # Traffic violations surcharge
        violations = features.get("prior_violations_3y", 0)
        if violations > 0:
            surcharges["prior_violations"] = self.base_rate * 0.07 * min(violations, 4)

        # Young/new driver surcharge
        driver_age = features.get("driver_age", 35)
        years_licensed = features.get("years_licensed", 10)
        if driver_age < 25 or years_licensed < 2:
            surcharges["new_young_driver"] = self.base_rate * 0.20

        # Older vehicle surcharge
        vehicle_age = features.get("vehicle_age_years", 0)
        if vehicle_age > 15:
            surcharges["older_vehicle"] = self.base_rate * 0.05

        return surcharges

    def project_premium_scenarios(
        self,
        features: Dict[str, float],
        base_risk_score: float,
    ) -> List[Dict[str, Any]]:
        """
        Compute premium projections under different improvement scenarios.
        Useful for the 'what-if' premium projection dashboard endpoint.
        """
        scenarios = [
            {
                "label": "Current",
                "description": "Your current driving profile",
                "risk_score": base_risk_score,
            },
            {
                "label": "No Hard Brakes",
                "description": "Eliminate hard braking events",
                "risk_score": max(0.0, base_risk_score - 0.08),
            },
            {
                "label": "Respect Speed Limits",
                "description": "Drive at or below posted speed limits",
                "risk_score": max(0.0, base_risk_score - 0.10),
            },
            {
                "label": "Reduce Night Driving",
                "description": "Limit nighttime trips by 50%",
                "risk_score": max(0.0, base_risk_score - 0.05),
            },
            {
                "label": "All Improvements",
                "description": "Apply all of the above changes",
                "risk_score": max(0.0, base_risk_score - 0.20),
            },
        ]

        results = []
        for s in scenarios:
            breakdown = self.calculate_premium(
                "projection", s["risk_score"], features
            )
            results.append({
                "label": s["label"],
                "description": s["description"],
                "risk_score": s["risk_score"],
                "monthly_premium": breakdown["final_premium"],
                "annual_premium": breakdown["annual_premium"],
                "savings_vs_current": 0.0,  # filled in below
            })

        current_monthly = results[0]["monthly_premium"]
        for r in results:
            r["savings_vs_current"] = round(current_monthly - r["monthly_premium"], 2)

        return results


# ─────────────────────────────────────────────────────────────────────────────
# Dynamic (Real-time) Pricing
# ─────────────────────────────────────────────────────────────────────────────

class DynamicPricing:
    """
    Applies temporary premium adjustments based on real-time trip data.
    Extreme behavior during a single trip can trigger a temporary surcharge
    that lasts until the next monthly review.
    """

    # Thresholds for real-time alerts
    EXTREME_BRAKE_G = 0.65       # Hard brake > 0.65G
    EXTREME_SPEED_EXCESS = 35    # km/h over limit

    def __init__(self, pricing_engine: PricingEngine):
        self.engine = pricing_engine
        self._active_adjustments: Dict[str, Dict] = {}  # user_id → adjustment

    def evaluate_real_time_adjustment(
        self,
        user_id: str,
        trip_events: List[Dict],
        risk_score: float,
    ) -> Optional[Dict[str, Any]]:
        """
        Inspect real-time events for extreme behaviour.
        If detected, apply a temporary multiplier.

        Returns the adjustment dict if triggered, else None.
        """
        severe_events = [
            e for e in trip_events
            if e.get("severity", 0) > 0.85
        ]
        extreme_brakes = [
            e for e in trip_events
            if e.get("event_type") == "hard_brake" and e.get("raw_value", 0) > self.EXTREME_BRAKE_G
        ]

        if len(severe_events) >= 3 or len(extreme_brakes) >= 2:
            adjustment = {
                "user_id": user_id,
                "triggered_at": datetime.utcnow().isoformat(),
                "expires_at": (datetime.utcnow() + timedelta(days=30)).isoformat(),
                "multiplier": 1.20,  # 20% temporary surcharge
                "reason": "Extreme driving events detected",
                "severe_event_count": len(severe_events),
                "extreme_brake_count": len(extreme_brakes),
            }
            self._active_adjustments[user_id] = adjustment
            return adjustment

        return None

    def calculate_periodic_premium(
        self,
        user_id: str,
        risk_score: float,
        features: Dict[str, float],
        period_days: int = 30,
    ) -> Dict[str, Any]:
        """
        Compute the final premium for a specific billing period,
        including any active real-time adjustments.
        """
        breakdown = self.engine.calculate_premium(user_id, risk_score, features, period_days)

        # Apply any active real-time adjustment
        adj = self._active_adjustments.get(user_id)
        if adj and datetime.fromisoformat(adj["expires_at"]) > datetime.utcnow():
            multiplier = adj["multiplier"]
            breakdown["final_premium"] = round(breakdown["final_premium"] * multiplier, 2)
            breakdown["annual_premium"] = round(breakdown["annual_premium"] * multiplier, 2)
            breakdown["surcharges"]["real_time_adjustment"] = round(
                breakdown["final_premium"] * (multiplier - 1), 2
            )
            breakdown["surcharge_total"] = sum(breakdown["surcharges"].values())

        return breakdown

    def get_active_adjustment(self, user_id: str) -> Optional[Dict]:
        adj = self._active_adjustments.get(user_id)
        if adj and datetime.fromisoformat(adj["expires_at"]) > datetime.utcnow():
            return adj
        return None
