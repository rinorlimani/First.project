"""
ML Risk Scoring Engine
======================
Implements an ensemble of models for driver risk assessment:

1. Ridge Regression  – interpretable baseline
2. Random Forest     – non-linear feature interactions
3. XGBoost           – gradient boosting, best raw performance
4. Deep Neural Net   – complex pattern recognition (TensorFlow/Keras)
5. Cox PH            – survival analysis (time-to-claim modeling)

An ensemble MetaLearner combines out-of-fold predictions via
a secondary linear model, yielding the final risk_score in [0, 1].

SHAP values are computed for tree-based models to explain predictions.
"""
from __future__ import annotations

import os
import warnings
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, mean_squared_error
import xgboost as xgb

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

MODELS_DIR = Path(os.getenv("MODELS_DIR", "models/trained"))
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Feature Engineering
# ─────────────────────────────────────────────────────────────────────────────

class FeatureEngineer:
    """
    Computes a structured feature vector from raw trip data.
    Pulls from PostgreSQL (trips, events) and InfluxDB (telemetry).
    For the POC, operates on in-memory trip lists.
    """

    def engineer_features(
        self,
        trips: List[Dict],
        driver_profile: Dict,
        lookback_days: int = 30,
    ) -> Dict[str, float]:
        """
        Build a feature dictionary from a list of trip dicts.

        Parameters
        ----------
        trips : list of dicts
            Each dict must contain trip metrics as produced by TelematicsDataGenerator.
        driver_profile : dict
            Static driver/vehicle attributes.
        lookback_days : int
            How many days back to consider.

        Returns
        -------
        dict mapping feature name → float value.
        """
        if not trips:
            return self._empty_features(driver_profile)

        # Filter to lookback window
        cutoff = datetime.utcnow() - timedelta(days=lookback_days)
        recent = [t for t in trips if t.get("start_time", datetime.utcnow()) >= cutoff]
        if not recent:
            recent = trips  # fall back to all

        return {
            **self._behavioral_features(recent),
            **self._exposure_features(recent, lookback_days),
            **self._contextual_features(driver_profile),
            **self._historical_features(driver_profile),
        }

    # ── Feature Groups ──────────────────────────────────────────────────────

    def _behavioral_features(self, trips: List[Dict]) -> Dict[str, float]:
        metrics_list = [t.get("metrics", {}) or {} for t in trips]

        def safe_mean(key, default=0.0):
            vals = [m.get(key, default) for m in metrics_list if m.get(key) is not None]
            return float(np.mean(vals)) if vals else default

        avg_speed_excess = safe_mean("avg_speed_over_limit_kmh")
        speeding_freq = safe_mean("time_over_limit_pct") / 100.0

        hard_brake_rate = safe_mean("hard_brakes_per_100km")
        rapid_accel_rate = safe_mean("rapid_accel_per_100km")
        sharp_turn_rate = safe_mean("sharp_turns_per_100km")

        smoothness_vals = [m.get("smoothness_score", 1.0) for m in metrics_list]
        avg_smoothness = float(np.mean(smoothness_vals)) if smoothness_vals else 1.0

        # Consistency: low std dev of trip score = consistent driver
        scores = [m.get("trip_score", 80) for m in metrics_list if "trip_score" in m]
        score_std = float(np.std(scores)) if len(scores) > 1 else 0.0
        consistency = max(0.0, 1.0 - score_std / 50.0)

        return {
            "avg_speed_excess_kmh": avg_speed_excess,
            "speeding_frequency": speeding_freq,
            "hard_brake_rate": hard_brake_rate,
            "rapid_accel_rate": rapid_accel_rate,
            "sharp_turn_rate": sharp_turn_rate,
            "avg_smoothness": avg_smoothness,
            "consistency_score": consistency,
        }

    def _exposure_features(self, trips: List[Dict], lookback_days: int) -> Dict[str, float]:
        metrics_list = [t.get("metrics", {}) or {} for t in trips]

        total_km = sum(m.get("distance_km", 0) for m in metrics_list)
        trips_per_week = len(trips) / max(lookback_days / 7, 1)
        night_pct = np.mean([m.get("is_night", False) for m in metrics_list])
        highway_pct = np.mean([m.get("pct_highway", 0) / 100.0 for m in metrics_list])
        urban_pct = np.mean([m.get("pct_urban", 0) / 100.0 for m in metrics_list])

        weather_vals = [m.get("weather", "clear") for m in metrics_list]
        bad_weather_pct = float(np.mean([w in ("rain", "snow", "fog", "storm") for w in weather_vals]))

        return {
            "total_distance_km": float(total_km),
            "trips_per_week": float(trips_per_week),
            "night_driving_pct": float(night_pct),
            "highway_pct": float(highway_pct),
            "urban_pct": float(urban_pct),
            "bad_weather_pct": float(bad_weather_pct),
            "area_risk_score": 0.4,  # Would come from ExternalDataIntegrator in production
        }

    def _contextual_features(self, profile: Dict) -> Dict[str, float]:
        return {
            "vehicle_safety_rating": float(profile.get("vehicle_safety_rating", 3.0)),
            "vehicle_age_years": float(
                datetime.utcnow().year - int(profile.get("vehicle_year", 2018))
            ),
            "annual_mileage_km": float(profile.get("annual_mileage_km", 15000)),
        }

    def _historical_features(self, profile: Dict) -> Dict[str, float]:
        dob = profile.get("date_of_birth", "1990-01-01")
        try:
            birth_year = int(dob[:4])
            driver_age = datetime.utcnow().year - birth_year
        except Exception:
            driver_age = 35

        return {
            "driver_age": float(driver_age),
            "years_licensed": float(profile.get("years_licensed", 10)),
            "prior_claims_3y": float(profile.get("prior_claims_3y", 0)),
            "prior_violations_3y": float(profile.get("prior_violations_3y", 0)),
        }

    @staticmethod
    def _empty_features(profile: Dict) -> Dict[str, float]:
        return {
            "avg_speed_excess_kmh": 0.0, "speeding_frequency": 0.0,
            "hard_brake_rate": 0.0, "rapid_accel_rate": 0.0,
            "sharp_turn_rate": 0.0, "avg_smoothness": 1.0,
            "consistency_score": 1.0, "total_distance_km": 0.0,
            "trips_per_week": 0.0, "night_driving_pct": 0.0,
            "highway_pct": 0.0, "urban_pct": 0.0, "bad_weather_pct": 0.0,
            "area_risk_score": 0.5, "vehicle_safety_rating": 3.0,
            "vehicle_age_years": 5.0, "annual_mileage_km": 15000.0,
            "driver_age": 35.0, "years_licensed": 10.0,
            "prior_claims_3y": 0.0, "prior_violations_3y": 0.0,
        }

    @property
    def feature_names(self) -> List[str]:
        return list(self._empty_features({}).keys())


# ─────────────────────────────────────────────────────────────────────────────
# Individual Model Wrappers
# ─────────────────────────────────────────────────────────────────────────────

class BaseRiskModel:
    """Abstract base for risk models."""
    name: str = "base"

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        raise NotImplementedError

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return probability of being a high-risk driver [0, 1]."""
        raise NotImplementedError

    def save(self) -> None:
        path = MODELS_DIR / f"{self.name}.pkl"
        joblib.dump(self, path)
        logger.info(f"Saved {self.name} → {path}")

    @classmethod
    def load(cls, name: str) -> "BaseRiskModel":
        return joblib.load(MODELS_DIR / f"{name}.pkl")


class RidgeRiskModel(BaseRiskModel):
    """
    Ridge regression baseline.
    Predicts a continuous risk score via a linear combination of features.
    Regularization (alpha) prevents overfitting on small datasets.
    """
    name = "ridge"

    def __init__(self, alpha: float = 1.0):
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ])

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        self.pipeline.fit(X, y)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw = self.pipeline.predict(X)
        return np.clip(raw, 0, 1)


class RandomForestRiskModel(BaseRiskModel):
    """
    Random Forest: captures non-linear feature interactions.
    Uses 200 trees; feature importance provides natural explainability.
    """
    name = "random_forest"

    def __init__(self, n_estimators: int = 200, random_state: int = 42):
        self.scaler = StandardScaler()
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=8,
            min_samples_leaf=5,
            random_state=random_state,
            n_jobs=-1,
        )
        self._feature_importances: Optional[np.ndarray] = None

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        X_s = self.scaler.fit_transform(X)
        self.model.fit(X_s, y)
        self._feature_importances = self.model.feature_importances_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        return np.clip(self.model.predict(X_s), 0, 1)

    @property
    def feature_importances(self) -> Optional[np.ndarray]:
        return self._feature_importances


class XGBoostRiskModel(BaseRiskModel):
    """
    XGBoost: gradient boosting for best predictive accuracy.
    Regularization via L1/L2 penalties and tree depth control.
    """
    name = "xgboost"

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        X_s = self.scaler.fit_transform(X)
        self.model.fit(X_s, y, verbose=False)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        return np.clip(self.model.predict(X_s), 0, 1)

    def get_feature_importance(self, feature_names: List[str]) -> Dict[str, float]:
        scores = self.model.feature_importances_
        return dict(zip(feature_names, scores.tolist()))


class NeuralNetRiskModel(BaseRiskModel):
    """
    Deep Neural Network using TensorFlow/Keras.
    Architecture: 21 → 64 → 32 → 16 → 1 (sigmoid output).
    Trained with early stopping and dropout for regularization.
    """
    name = "neural_net"

    def __init__(self):
        self.scaler = StandardScaler()
        self.model = None
        self._build_model()

    def _build_model(self):
        try:
            import tensorflow as tf
            from tensorflow import keras

            self.model = keras.Sequential([
                keras.layers.Input(shape=(21,)),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.BatchNormalization(),
                keras.layers.Dropout(0.3),
                keras.layers.Dense(32, activation="relu"),
                keras.layers.BatchNormalization(),
                keras.layers.Dropout(0.2),
                keras.layers.Dense(16, activation="relu"),
                keras.layers.Dense(1, activation="sigmoid"),
            ])
            self.model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=0.001),
                loss="mse",
                metrics=["mae"],
            )
        except ImportError:
            logger.warning("TensorFlow not available; NeuralNetRiskModel will use fallback.")
            self.model = None

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        if self.model is None:
            return
        import tensorflow as tf
        X_s = self.scaler.fit_transform(X)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
        ]
        self.model.fit(
            X_s, y,
            epochs=100,
            batch_size=32,
            validation_split=0.15,
            callbacks=callbacks,
            verbose=0,
        )

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            # Fallback: random noise around 0.5
            return np.clip(np.random.normal(0.5, 0.1, len(X)), 0, 1)
        X_s = self.scaler.transform(X)
        return self.model.predict(X_s, verbose=0).flatten()


class SurvivalRiskModel(BaseRiskModel):
    """
    Cox Proportional Hazards model (survival analysis).
    Models time-to-first-claim rather than binary outcome.
    Useful for long-tail risk events and policy tenure modeling.
    Uses the `lifelines` library.
    """
    name = "survival"

    def __init__(self):
        from lifelines import CoxPHFitter
        self.scaler = StandardScaler()
        self.fitter = CoxPHFitter(penalizer=0.1)
        self._trained = False
        self._feature_names: List[str] = []

    def train(self, X: np.ndarray, y: np.ndarray, durations: Optional[np.ndarray] = None) -> None:
        """
        y here represents claim indicator (0/1).
        durations (in days) represent observation window; simulated if not provided.
        """
        self._feature_names = [f"f{i}" for i in range(X.shape[1])]
        df = pd.DataFrame(X, columns=self._feature_names)
        df["duration"] = durations if durations is not None else np.random.uniform(30, 365, len(y))
        df["event"] = y.astype(int)
        try:
            self.fitter.fit(df, duration_col="duration", event_col="event")
            self._trained = True
        except Exception as e:
            logger.warning(f"Survival model training failed: {e}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self._trained:
            return np.clip(np.random.normal(0.4, 0.15, len(X)), 0, 1)
        df = pd.DataFrame(X, columns=self._feature_names)
        # Predict partial hazard, normalize to [0, 1]
        hazard = self.fitter.predict_partial_hazard(df).values
        return np.clip((hazard - hazard.min()) / (hazard.max() - hazard.min() + 1e-8), 0, 1)


# ─────────────────────────────────────────────────────────────────────────────
# Ensemble MetaLearner
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ModelPerformance:
    model_name: str
    auc: float = 0.0
    rmse: float = 0.0
    weight: float = 0.2


class MetaLearner:
    """
    Stacked ensemble: combines base model predictions via a secondary linear model.
    Trained on out-of-fold (OOF) predictions to avoid leakage.
    Provides dynamic weighting based on validation performance.
    """

    def __init__(self):
        self.base_models: List[BaseRiskModel] = [
            RidgeRiskModel(),
            RandomForestRiskModel(),
            XGBoostRiskModel(),
            NeuralNetRiskModel(),
            SurvivalRiskModel(),
        ]
        self.meta_model = Ridge(alpha=0.5, positive=True)
        self.performance: List[ModelPerformance] = []
        self._trained = False

    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Train all base models and the meta-learner.
        Returns validation metrics per model.
        """
        n, d = X.shape
        oof_preds = np.zeros((n, len(self.base_models)))

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        y_binary = (y > 0.5).astype(int)

        for m_idx, model in enumerate(self.base_models):
            fold_preds = np.zeros(n)
            for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y_binary)):
                X_tr, X_val = X[train_idx], X[val_idx]
                y_tr = y[train_idx]
                model.train(X_tr, y_tr)
                fold_preds[val_idx] = model.predict_proba(X_val)

            oof_preds[:, m_idx] = fold_preds

            # Re-train on full data
            model.train(X, y)

            # Performance metrics
            auc = roc_auc_score(y_binary, fold_preds) if len(np.unique(y_binary)) > 1 else 0.5
            rmse = float(np.sqrt(mean_squared_error(y, fold_preds)))
            self.performance.append(ModelPerformance(
                model_name=model.name, auc=auc, rmse=rmse,
                weight=1.0 / (rmse + 1e-6),
            ))
            logger.info(f"Model {model.name}: AUC={auc:.3f} RMSE={rmse:.4f}")

        # Normalize weights
        total_w = sum(p.weight for p in self.performance)
        for p in self.performance:
            p.weight /= total_w

        # Train meta-model on OOF predictions
        self.meta_model.fit(oof_preds, y)
        self._trained = True
        logger.info("MetaLearner training complete.")

        return {p.model_name: p.auc for p in self.performance}

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, List[Dict]]:
        """
        Generate ensemble prediction.

        Returns
        -------
        ensemble_score : np.ndarray of shape (n,), values in [0, 1]
        model_preds    : list of dicts with per-model predictions
        """
        base_preds = np.column_stack([
            model.predict_proba(X) for model in self.base_models
        ])

        if self._trained:
            ensemble = np.clip(self.meta_model.predict(base_preds), 0, 1)
        else:
            # Weighted average fallback
            weights = np.array([p.weight for p in self.performance]) if self.performance else None
            ensemble = np.average(base_preds, axis=1, weights=weights)

        model_preds = [
            {
                "model_name": model.name,
                "risk_score": float(base_preds[0, i]),
                "weight": self.performance[i].weight if self.performance else 1 / len(self.base_models),
            }
            for i, model in enumerate(self.base_models)
        ]

        return ensemble, model_preds

    def get_feature_importance(self, feature_names: List[str]) -> Dict[str, float]:
        """Return XGBoost feature importances (most informative model)."""
        for model in self.base_models:
            if isinstance(model, XGBoostRiskModel):
                return model.get_feature_importance(feature_names)
        return {}

    def save_all(self) -> None:
        for model in self.base_models:
            try:
                model.save()
            except Exception as e:
                logger.warning(f"Could not save {model.name}: {e}")

    def explain_prediction(
        self,
        X: np.ndarray,
        feature_names: List[str],
    ) -> Dict[str, float]:
        """
        Compute SHAP values for the XGBoost model to explain a prediction.
        Returns feature_name → SHAP value mapping.
        """
        try:
            import shap
            for model in self.base_models:
                if isinstance(model, XGBoostRiskModel):
                    X_s = model.scaler.transform(X)
                    explainer = shap.TreeExplainer(model.model)
                    shap_vals = explainer.shap_values(X_s)
                    return dict(zip(feature_names, shap_vals[0].tolist()))
        except Exception as e:
            logger.warning(f"SHAP computation failed: {e}")
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# Risk Score Service
# ─────────────────────────────────────────────────────────────────────────────

class RiskScoringService:
    """
    High-level service that:
    1. Engineers features from raw trip data.
    2. Runs the ensemble MetaLearner.
    3. Computes component risk scores.
    4. Returns a structured RiskScoreResult.
    """

    RISK_TIERS = [
        (0.25, "low"),
        (0.50, "medium"),
        (0.75, "high"),
        (1.00, "very_high"),
    ]

    def __init__(self, meta_learner: Optional[MetaLearner] = None):
        self.engineer = FeatureEngineer()
        self.meta = meta_learner or MetaLearner()

    def score_user(
        self,
        user_id: str,
        trips: List[Dict],
        driver_profile: Dict,
    ) -> Dict[str, Any]:
        """
        Compute a full risk score result for a user.

        Returns
        -------
        dict matching the RiskScoreResult schema.
        """
        features = self.engineer.engineer_features(trips, driver_profile)
        feature_names = list(features.keys())
        X = np.array([list(features.values())])

        ensemble_scores, model_preds = self.meta.predict(X)
        risk_score = float(ensemble_scores[0])

        # Compute component risk scores
        speed_risk = self._component_score(
            features["avg_speed_excess_kmh"] / 40.0,
            features["speeding_frequency"],
        )
        braking_risk = self._component_score(
            features["hard_brake_rate"] / 20.0,
        )
        accel_risk = self._component_score(
            features["rapid_accel_rate"] / 15.0,
        )
        time_risk = self._component_score(
            features["night_driving_pct"] * 1.5,
            features["bad_weather_pct"],
        )
        exposure_risk = self._component_score(
            features["total_distance_km"] / 30000.0,
            features["area_risk_score"],
        )

        shap_vals = self.meta.explain_prediction(X, feature_names)
        top_factors = sorted(shap_vals, key=lambda k: abs(shap_vals[k]), reverse=True)[:5]

        risk_tier = next(
            tier for threshold, tier in self.RISK_TIERS if risk_score <= threshold
        )

        return {
            "user_id": user_id,
            "computed_at": datetime.utcnow().isoformat(),
            "risk_score": round(risk_score, 4),
            "risk_tier": risk_tier,
            "speed_risk": round(speed_risk, 3),
            "braking_risk": round(braking_risk, 3),
            "acceleration_risk": round(accel_risk, 3),
            "time_risk": round(time_risk, 3),
            "exposure_risk": round(exposure_risk, 3),
            "model_predictions": model_preds,
            "shap_values": shap_vals,
            "top_risk_factors": top_factors,
            "features": features,
        }

    @staticmethod
    def _component_score(*values: float) -> float:
        """Normalize and combine multiple raw component values to [0, 1]."""
        if not values:
            return 0.0
        mean = sum(values) / len(values)
        return float(min(1.0, max(0.0, mean)))


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic Training Data Generator (for model bootstrap)
# ─────────────────────────────────────────────────────────────────────────────

def generate_synthetic_training_data(n_samples: int = 2000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate labelled synthetic training data to bootstrap the ML models.
    Each sample is a feature vector; label is risk score in [0, 1].
    Uses a hand-crafted formula that mirrors domain knowledge.
    """
    np.random.seed(42)
    n = n_samples

    data = {
        "avg_speed_excess_kmh": np.clip(np.random.normal(5, 12, n), -15, 60),
        "speeding_frequency": np.clip(np.random.beta(2, 6, n), 0, 1),
        "hard_brake_rate": np.clip(np.random.exponential(3, n), 0, 30),
        "rapid_accel_rate": np.clip(np.random.exponential(2.5, n), 0, 25),
        "sharp_turn_rate": np.clip(np.random.exponential(2, n), 0, 20),
        "avg_smoothness": np.clip(np.random.normal(0.75, 0.15, n), 0, 1),
        "consistency_score": np.clip(np.random.normal(0.80, 0.12, n), 0, 1),
        "total_distance_km": np.clip(np.random.normal(1200, 600, n), 0, 6000),
        "trips_per_week": np.clip(np.random.normal(8, 4, n), 0, 30),
        "night_driving_pct": np.clip(np.random.beta(2, 8, n), 0, 1),
        "highway_pct": np.clip(np.random.beta(3, 5, n), 0, 1),
        "urban_pct": np.clip(np.random.beta(4, 4, n), 0, 1),
        "bad_weather_pct": np.clip(np.random.beta(2, 10, n), 0, 1),
        "area_risk_score": np.clip(np.random.beta(3, 5, n), 0, 1),
        "vehicle_safety_rating": np.clip(np.random.normal(3.0, 0.8, n), 1, 5),
        "vehicle_age_years": np.clip(np.random.normal(7, 5, n), 0, 25),
        "annual_mileage_km": np.clip(np.random.normal(15000, 6000, n), 1000, 60000),
        "driver_age": np.clip(np.random.normal(38, 12, n), 17, 85),
        "years_licensed": np.clip(np.random.normal(12, 8, n), 0, 60),
        "prior_claims_3y": np.clip(np.random.poisson(0.3, n), 0, 5),
        "prior_violations_3y": np.clip(np.random.poisson(0.5, n), 0, 8),
    }

    X = np.column_stack(list(data.values()))

    # Risk score formula (domain-informed):
    y = (
        0.20 * np.clip(data["avg_speed_excess_kmh"] / 40, 0, 1) +
        0.15 * data["speeding_frequency"] +
        0.15 * np.clip(data["hard_brake_rate"] / 20, 0, 1) +
        0.10 * np.clip(data["rapid_accel_rate"] / 15, 0, 1) +
        0.08 * (1 - data["avg_smoothness"]) +
        0.07 * data["night_driving_pct"] +
        0.06 * data["bad_weather_pct"] +
        0.05 * data["area_risk_score"] +
        0.05 * np.clip(data["prior_claims_3y"] / 3, 0, 1) +
        0.04 * np.clip(data["prior_violations_3y"] / 5, 0, 1) +
        0.03 * (1 - np.clip(data["vehicle_safety_rating"] / 5, 0, 1)) +
        0.02 * np.clip(data["vehicle_age_years"] / 25, 0, 1)
    )

    # Add small noise to simulate real-world uncertainty
    y = np.clip(y + np.random.normal(0, 0.03, n), 0, 1)

    return X.astype(np.float32), y.astype(np.float32)
