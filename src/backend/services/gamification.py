"""
Gamification Engine
===================
Motivates safer driving through points, badges, levels, and leaderboards.
"""
from __future__ import annotations

from datetime import datetime
from typing import List, Dict, Any, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Badge Definitions
# ─────────────────────────────────────────────────────────────────────────────

BADGE_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "achievement_id": "first_trip",
        "name": "First Journey",
        "description": "Complete your first recorded trip",
        "icon": "🚗",
        "condition": lambda stats: stats["total_trips"] >= 1,
        "points": 50,
    },
    {
        "achievement_id": "safe_week",
        "name": "Safe Week",
        "description": "Achieve a trip score of 80+ on every trip for 7 consecutive days",
        "icon": "⭐",
        "condition": lambda stats: stats.get("safe_days_streak", 0) >= 7,
        "points": 200,
    },
    {
        "achievement_id": "smooth_operator",
        "name": "Smooth Operator",
        "description": "Maintain average smoothness score > 0.90 over 20+ trips",
        "icon": "🎯",
        "condition": lambda stats: stats.get("avg_smoothness", 0) > 0.90 and stats["total_trips"] >= 20,
        "points": 300,
    },
    {
        "achievement_id": "night_owl",
        "name": "Night Owl",
        "description": "Complete 10 safe night trips (score ≥ 75)",
        "icon": "🦉",
        "condition": lambda stats: stats.get("safe_night_trips", 0) >= 10,
        "points": 150,
    },
    {
        "achievement_id": "speed_demon_reformed",
        "name": "Reformed Racer",
        "description": "No speeding events for 30 consecutive days",
        "icon": "🏁",
        "condition": lambda stats: stats.get("no_speeding_days", 0) >= 30,
        "points": 400,
    },
    {
        "achievement_id": "low_mileage_hero",
        "name": "Eco-Commuter",
        "description": "Drive less than 500 km in a month",
        "icon": "🌱",
        "condition": lambda stats: stats.get("monthly_km", 9999) < 500,
        "points": 100,
    },
    {
        "achievement_id": "brake_master",
        "name": "Brake Master",
        "description": "Zero hard brake events in 15 consecutive trips",
        "icon": "🛡️",
        "condition": lambda stats: stats.get("trips_without_hard_brake", 0) >= 15,
        "points": 250,
    },
    {
        "achievement_id": "distance_milestone_1k",
        "name": "1,000 km Club",
        "description": "Accumulate 1,000 km of safe driving",
        "icon": "🏅",
        "condition": lambda stats: stats.get("total_safe_km", 0) >= 1000,
        "points": 100,
    },
    {
        "achievement_id": "distance_milestone_10k",
        "name": "10,000 km Club",
        "description": "Accumulate 10,000 km of safe driving",
        "icon": "🥇",
        "condition": lambda stats: stats.get("total_safe_km", 0) >= 10000,
        "points": 500,
    },
    {
        "achievement_id": "perfect_trip",
        "name": "Perfect Run",
        "description": "Complete a trip with a score of 100",
        "icon": "💯",
        "condition": lambda stats: stats.get("max_trip_score", 0) >= 100,
        "points": 150,
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# Level System
# ─────────────────────────────────────────────────────────────────────────────

LEVELS = [
    {"level": 1, "name": "Learner",      "min_points": 0},
    {"level": 2, "name": "Cautious",     "min_points": 200},
    {"level": 3, "name": "Steady",       "min_points": 500},
    {"level": 4, "name": "Confident",    "min_points": 1000},
    {"level": 5, "name": "Skilled",      "min_points": 2000},
    {"level": 6, "name": "Experienced",  "min_points": 3500},
    {"level": 7, "name": "Expert",       "min_points": 5500},
    {"level": 8, "name": "Elite",        "min_points": 8000},
    {"level": 9, "name": "Master",       "min_points": 12000},
    {"level": 10, "name": "Legend",      "min_points": 20000},
]


def get_level(points: int) -> Dict[str, Any]:
    current = LEVELS[0]
    next_lvl = None
    for i, lvl in enumerate(LEVELS):
        if points >= lvl["min_points"]:
            current = lvl
            next_lvl = LEVELS[i + 1] if i + 1 < len(LEVELS) else None
    progress = 0.0
    if next_lvl:
        span = next_lvl["min_points"] - current["min_points"]
        progress = min(1.0, (points - current["min_points"]) / span)
    return {
        "level": current["level"],
        "name": current["name"],
        "points": points,
        "next_level": next_lvl,
        "progress_to_next": round(progress, 3),
        "points_to_next": (next_lvl["min_points"] - points) if next_lvl else 0,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Gamification Engine
# ─────────────────────────────────────────────────────────────────────────────

class GamificationEngine:
    """
    Evaluates a user's driving history and awards points, badges, and levels.
    """

    def evaluate_user_progress(
        self,
        user_id: str,
        trips: List[Dict],
        existing_achievements: List[str],
    ) -> Dict[str, Any]:
        """
        Compute current points, level, new badges, and leaderboard ranking.

        Parameters
        ----------
        user_id : str
        trips : list of trip dicts (with metrics embedded)
        existing_achievements : list of already-earned achievement_ids

        Returns
        -------
        dict with points, level, new_badges, all_badges
        """
        stats = self._compute_stats(trips)
        points = self._compute_points(stats)
        level_info = get_level(points)

        all_badges = []
        new_badges = []

        for badge_def in BADGE_DEFINITIONS:
            earned = badge_def["achievement_id"] in existing_achievements
            newly_earned = False

            if not earned:
                try:
                    if badge_def["condition"](stats):
                        earned = True
                        newly_earned = True
                        new_badges.append({
                            "achievement_id": badge_def["achievement_id"],
                            "name": badge_def["name"],
                            "description": badge_def["description"],
                            "icon": badge_def["icon"],
                            "earned_at": datetime.utcnow().isoformat(),
                            "points_awarded": badge_def["points"],
                        })
                        points += badge_def["points"]
                except Exception:
                    pass

            # Compute partial progress for unearned badges
            progress = 1.0 if earned else self._estimate_progress(badge_def, stats)

            all_badges.append({
                "achievement_id": badge_def["achievement_id"],
                "name": badge_def["name"],
                "description": badge_def["description"],
                "icon": badge_def["icon"],
                "earned": earned,
                "progress": progress,
                "earned_at": None,
            })

        # Recalculate level with badge bonus
        level_info = get_level(points)

        return {
            "user_id": user_id,
            "points": points,
            "level": level_info,
            "new_badges": new_badges,
            "all_badges": all_badges,
            "stats": stats,
        }

    def _compute_stats(self, trips: List[Dict]) -> Dict[str, Any]:
        """Derive statistics from trip list for badge evaluation."""
        if not trips:
            return {"total_trips": 0}

        metrics_list = [t.get("metrics") or {} for t in trips]
        scores = [m.get("trip_score", 0) for m in metrics_list if "trip_score" in m]
        distances = [m.get("distance_km", 0) for m in metrics_list]
        hard_brake_rates = [m.get("hard_brakes_per_100km", 999) for m in metrics_list]
        night_flags = [m.get("is_night", False) for m in metrics_list]

        safe_trips = [s for s in scores if s >= 75]
        safe_night = sum(1 for i, s in enumerate(scores) if s >= 75 and night_flags[i])
        safe_km = sum(d for d, s in zip(distances, scores) if s >= 75)

        # Consecutive safe days streak (simplified)
        safe_streak = 0
        for s in reversed(scores):
            if s >= 80:
                safe_streak += 1
            else:
                break

        # Trips without hard brake
        no_hard_brake_streak = 0
        for hb in reversed(hard_brake_rates):
            if hb == 0:
                no_hard_brake_streak += 1
            else:
                break

        avg_smoothness = (
            sum(m.get("smoothness_score", 0) for m in metrics_list) / len(metrics_list)
            if metrics_list else 0.0
        )

        return {
            "total_trips": len(trips),
            "total_km": round(sum(distances), 1),
            "total_safe_km": round(safe_km, 1),
            "avg_trip_score": round(sum(scores) / len(scores), 1) if scores else 0,
            "max_trip_score": max(scores) if scores else 0,
            "safe_trips_count": len(safe_trips),
            "safe_night_trips": safe_night,
            "safe_days_streak": safe_streak,
            "trips_without_hard_brake": no_hard_brake_streak,
            "avg_smoothness": round(avg_smoothness, 3),
            "monthly_km": round(sum(distances), 1),  # assumes trips are from one month
            "no_speeding_days": 0,  # Would need timestamp analysis
        }

    def _compute_points(self, stats: Dict) -> int:
        """Earn points from safe driving metrics."""
        pts = 0
        pts += stats.get("total_trips", 0) * 10
        pts += int(stats.get("total_safe_km", 0) * 0.1)
        pts += int(stats.get("avg_trip_score", 0) * 2)
        pts += stats.get("safe_days_streak", 0) * 15
        pts += stats.get("trips_without_hard_brake", 0) * 20
        return pts

    def _estimate_progress(self, badge_def: Dict, stats: Dict) -> float:
        """Heuristic progress estimate for a badge not yet earned."""
        aid = badge_def["achievement_id"]
        if aid == "safe_week":
            return min(1.0, stats.get("safe_days_streak", 0) / 7)
        if aid == "brake_master":
            return min(1.0, stats.get("trips_without_hard_brake", 0) / 15)
        if aid == "distance_milestone_1k":
            return min(1.0, stats.get("total_safe_km", 0) / 1000)
        if aid == "distance_milestone_10k":
            return min(1.0, stats.get("total_safe_km", 0) / 10000)
        if aid == "first_trip":
            return 0.0 if stats.get("total_trips", 0) == 0 else 1.0
        if aid == "night_owl":
            return min(1.0, stats.get("safe_night_trips", 0) / 10)
        return 0.0
