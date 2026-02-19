import { useState, useEffect, useCallback } from "react";
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, Radar,
  BarChart, Bar, Cell
} from "recharts";

// ─────────────────────────────────────────────────────────────────────────────
// Constants & Config
// ─────────────────────────────────────────────────────────────────────────────

const API_BASE = process.env.REACT_APP_API_URL || "http://localhost:8000";

const COLORS = {
  primary: "#0d9488",
  secondary: "#0f172a",
  accent: "#f59e0b",
  danger: "#ef4444",
  success: "#22c55e",
  muted: "#94a3b8",
  bg: "#0f172a",
  surface: "#1e293b",
  surface2: "#334155",
  border: "#334155",
  text: "#f1f5f9",
  textMuted: "#94a3b8",
};

const RISK_COLORS = {
  low: "#22c55e",
  medium: "#f59e0b",
  high: "#f97316",
  very_high: "#ef4444",
};

// ─────────────────────────────────────────────────────────────────────────────
// API Client
// ─────────────────────────────────────────────────────────────────────────────

const api = {
  async request(path, method = "GET", body = null) {
    const token = localStorage.getItem("token");
    const headers = {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    };
    const res = await fetch(`${API_BASE}${path}`, {
      method,
      headers,
      ...(body ? { body: JSON.stringify(body) } : {}),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: "Unknown error" }));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    return res.json();
  },

  login: (email, password) =>
    api.request("/api/v1/auth/login", "POST", { email, password }),
  getDashboard: () => api.request("/api/v1/user/dashboard"),
  getTrips: (limit = 20, days = 30) =>
    api.request(`/api/v1/trips?limit=${limit}&days=${days}`),
  getScoreHistory: (days = 90) =>
    api.request(`/api/v1/score/history?days=${days}`),
  getPremiumProjection: () => api.request("/api/v1/premium/projection"),
  getAchievements: () => api.request("/api/v1/achievements"),
  getLeaderboard: () => api.request("/api/v1/leaderboard"),
  getTripDetail: (tripId) => api.request(`/api/v1/trips/${tripId}`),
  simulateTrips: (days = 7) =>
    api.request(`/api/v1/dev/simulate-trips?days=${days}`, "POST"),
  recomputeScore: () => api.request("/api/v1/score/recompute", "POST"),
  getDemoUsers: () => api.request("/api/v1/dev/demo-users"),
};

// ─────────────────────────────────────────────────────────────────────────────
// Utility Helpers
// ─────────────────────────────────────────────────────────────────────────────

const fmt = {
  score: (s) => s != null ? Math.round((1 - s) * 100) : "--",
  pct: (v) => v != null ? `${Math.round(v)}%` : "--",
  km: (v) => v != null ? `${Math.round(v).toLocaleString()} km` : "--",
  money: (v) => v != null ? `$${v.toFixed(2)}` : "--",
  date: (s) => {
    if (!s) return "--";
    const d = new Date(s);
    return d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
  },
  time: (s) => {
    if (!s) return "--";
    const d = new Date(s);
    return d.toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });
  },
  duration: (min) => {
    if (!min) return "--";
    const h = Math.floor(min / 60);
    const m = Math.round(min % 60);
    return h > 0 ? `${h}h ${m}m` : `${m}m`;
  },
  tier: (t) => ({
    low: "Low Risk",
    medium: "Moderate Risk",
    high: "High Risk",
    very_high: "Very High Risk",
  }[t] || t),
};

const getRiskColor = (tier) => RISK_COLORS[tier] || COLORS.muted;
const getScoreColor = (score) => {
  if (score >= 80) return COLORS.success;
  if (score >= 60) return COLORS.accent;
  if (score >= 40) return "#f97316";
  return COLORS.danger;
};

// ─────────────────────────────────────────────────────────────────────────────
// Sub-Components
// ─────────────────────────────────────────────────────────────────────────────

function Spinner() {
  return (
    <div style={{ display: "flex", justifyContent: "center", padding: "2rem" }}>
      <div style={{
        width: 36, height: 36,
        border: `3px solid ${COLORS.surface2}`,
        borderTopColor: COLORS.primary,
        borderRadius: "50%",
        animation: "spin 0.8s linear infinite",
      }} />
    </div>
  );
}

function Card({ children, style = {} }) {
  return (
    <div style={{
      background: COLORS.surface,
      border: `1px solid ${COLORS.border}`,
      borderRadius: 12,
      padding: "1.25rem",
      ...style,
    }}>
      {children}
    </div>
  );
}

function Badge({ text, color = COLORS.primary }) {
  return (
    <span style={{
      background: color + "22",
      color,
      border: `1px solid ${color}55`,
      borderRadius: 20,
      padding: "2px 10px",
      fontSize: 11,
      fontWeight: 600,
      letterSpacing: "0.05em",
      textTransform: "uppercase",
    }}>{text}</span>
  );
}

// ── Score Ring ────────────────────────────────────────────────────────────

function ScoreRing({ score, size = 120, tier }) {
  const r = (size - 16) / 2;
  const circ = 2 * Math.PI * r;
  const offset = circ - (score / 100) * circ;
  const color = getScoreColor(score);

  return (
    <div style={{ position: "relative", width: size, height: size }}>
      <svg width={size} height={size} style={{ transform: "rotate(-90deg)" }}>
        <circle cx={size / 2} cy={size / 2} r={r}
          fill="none" stroke={COLORS.surface2} strokeWidth={8} />
        <circle cx={size / 2} cy={size / 2} r={r}
          fill="none" stroke={color} strokeWidth={8}
          strokeDasharray={circ} strokeDashoffset={offset}
          strokeLinecap="round"
          style={{ transition: "stroke-dashoffset 1s ease" }}
        />
      </svg>
      <div style={{
        position: "absolute", inset: 0, display: "flex",
        flexDirection: "column", alignItems: "center", justifyContent: "center",
      }}>
        <span style={{ fontSize: size * 0.24, fontWeight: 800, color, lineHeight: 1 }}>
          {score}
        </span>
        <span style={{ fontSize: 10, color: COLORS.textMuted, marginTop: 2 }}>/ 100</span>
      </div>
    </div>
  );
}

// ── Score Overview Card ───────────────────────────────────────────────────

function ScoreOverview({ scoreData }) {
  if (!scoreData) return <Card><p style={{ color: COLORS.textMuted }}>No score data available.</p></Card>;

  const safeScore = fmt.score(scoreData.risk_score);
  const components = [
    { label: "Speed", value: scoreData.speed_risk, key: "speed_risk" },
    { label: "Braking", value: scoreData.braking_risk, key: "braking_risk" },
    { label: "Acceleration", value: scoreData.acceleration_risk, key: "acceleration_risk" },
    { label: "Time/Weather", value: scoreData.time_risk, key: "time_risk" },
    { label: "Exposure", value: scoreData.exposure_risk, key: "exposure_risk" },
  ];

  return (
    <Card>
      <div style={{ display: "flex", gap: "1.5rem", alignItems: "center", flexWrap: "wrap" }}>
        <div style={{ textAlign: "center" }}>
          <ScoreRing score={safeScore} tier={scoreData.risk_tier} />
          <div style={{ marginTop: 8 }}>
            <Badge
              text={fmt.tier(scoreData.risk_tier)}
              color={getRiskColor(scoreData.risk_tier)}
            />
          </div>
        </div>
        <div style={{ flex: 1, minWidth: 200 }}>
          <h3 style={{ color: COLORS.text, fontWeight: 700, marginBottom: 16, fontSize: 15 }}>
            Risk Components
          </h3>
          {components.map((c) => {
            const pct = Math.round(c.value * 100);
            const barColor = pct < 30 ? COLORS.success : pct < 60 ? COLORS.accent : COLORS.danger;
            return (
              <div key={c.key} style={{ marginBottom: 10 }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 4 }}>
                  <span style={{ fontSize: 12, color: COLORS.textMuted }}>{c.label}</span>
                  <span style={{ fontSize: 12, color: barColor, fontWeight: 600 }}>{pct}%</span>
                </div>
                <div style={{
                  height: 6, background: COLORS.surface2, borderRadius: 3, overflow: "hidden",
                }}>
                  <div style={{
                    height: "100%", width: `${pct}%`, background: barColor,
                    borderRadius: 3, transition: "width 0.8s ease",
                  }} />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {scoreData.top_risk_factors?.length > 0 && (
        <div style={{ marginTop: 16, paddingTop: 16, borderTop: `1px solid ${COLORS.border}` }}>
          <p style={{ fontSize: 12, color: COLORS.textMuted, marginBottom: 8 }}>
            Top risk factors
          </p>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            {scoreData.top_risk_factors.slice(0, 4).map((f) => (
              <span key={f} style={{
                fontSize: 11, background: COLORS.danger + "22", color: COLORS.danger,
                border: `1px solid ${COLORS.danger}44`, borderRadius: 4, padding: "2px 8px",
              }}>
                {f.replace(/_/g, " ")}
              </span>
            ))}
          </div>
        </div>
      )}
    </Card>
  );
}

// ── Premium Card ──────────────────────────────────────────────────────────

function PremiumCard({ premium }) {
  if (!premium) return <Card><Spinner /></Card>;

  const multiplierPct = Math.round((premium.risk_multiplier - 1) * 100);
  const multiplierLabel = multiplierPct >= 0 ? `+${multiplierPct}%` : `${multiplierPct}%`;
  const multiplierColor = multiplierPct > 0 ? COLORS.danger : COLORS.success;

  return (
    <Card>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
        <div>
          <p style={{ fontSize: 12, color: COLORS.textMuted, marginBottom: 4 }}>Monthly Premium</p>
          <p style={{ fontSize: 36, fontWeight: 800, color: COLORS.primary, letterSpacing: "-1px" }}>
            {fmt.money(premium.final_premium)}
          </p>
          <p style={{ fontSize: 12, color: COLORS.textMuted }}>
            {fmt.money(premium.annual_premium)} / year
          </p>
        </div>
        <div style={{ textAlign: "right" }}>
          <p style={{ fontSize: 12, color: COLORS.textMuted }}>Risk multiplier</p>
          <p style={{ fontSize: 22, fontWeight: 700, color: multiplierColor }}>
            {multiplierLabel}
          </p>
        </div>
      </div>

      <div style={{
        marginTop: 16, paddingTop: 16, borderTop: `1px solid ${COLORS.border}`,
        display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8,
      }}>
        <div>
          <p style={{ fontSize: 11, color: COLORS.textMuted }}>Base Rate</p>
          <p style={{ fontSize: 14, color: COLORS.text, fontWeight: 600 }}>
            {fmt.money(premium.base_premium)}
          </p>
        </div>
        <div>
          <p style={{ fontSize: 11, color: COLORS.textMuted }}>Usage Adj.</p>
          <p style={{ fontSize: 14, color: COLORS.text, fontWeight: 600 }}>
            ×{premium.usage_adjustment?.toFixed(3)}
          </p>
        </div>
        <div>
          <p style={{ fontSize: 11, color: COLORS.success }}>Discounts</p>
          <p style={{ fontSize: 14, color: COLORS.success, fontWeight: 600 }}>
            -{fmt.money(premium.discount_total)}
          </p>
        </div>
        <div>
          <p style={{ fontSize: 11, color: COLORS.danger }}>Surcharges</p>
          <p style={{ fontSize: 14, color: COLORS.danger, fontWeight: 600 }}>
            +{fmt.money(premium.surcharge_total)}
          </p>
        </div>
      </div>

      {/* Discount breakdown */}
      {premium.discounts && Object.keys(premium.discounts).length > 0 && (
        <div style={{ marginTop: 12 }}>
          <p style={{ fontSize: 11, color: COLORS.textMuted, marginBottom: 6 }}>Applied Discounts</p>
          {Object.entries(premium.discounts).map(([k, v]) => (
            <div key={k} style={{
              display: "flex", justifyContent: "space-between",
              fontSize: 11, color: COLORS.success, marginBottom: 2,
            }}>
              <span>{k.replace(/_/g, " ")}</span>
              <span>-{fmt.money(v)}</span>
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}

// ── Score Trend Chart ──────────────────────────────────────────────────────

function ScoreTrendChart({ history }) {
  if (!history?.length) return (
    <Card><p style={{ color: COLORS.textMuted, textAlign: "center" }}>No history yet.</p></Card>
  );

  return (
    <Card>
      <h3 style={{ color: COLORS.text, fontWeight: 700, marginBottom: 16, fontSize: 14 }}>
        Safety Score Trend (90 days)
      </h3>
      <ResponsiveContainer width="100%" height={180}>
        <LineChart data={history} margin={{ top: 4, right: 8, bottom: 0, left: -20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={COLORS.surface2} />
          <XAxis
            dataKey="date"
            tick={{ fill: COLORS.textMuted, fontSize: 10 }}
            tickFormatter={(v) => v?.slice(5)}
          />
          <YAxis tick={{ fill: COLORS.textMuted, fontSize: 10 }} domain={[0, 100]} />
          <Tooltip
            contentStyle={{ background: COLORS.surface2, border: "none", borderRadius: 8, fontSize: 12 }}
            labelStyle={{ color: COLORS.textMuted }}
            itemStyle={{ color: COLORS.primary }}
          />
          <Line
            type="monotone" dataKey="score" stroke={COLORS.primary}
            strokeWidth={2.5} dot={false} activeDot={{ r: 4, fill: COLORS.primary }}
            name="Safety Score"
          />
        </LineChart>
      </ResponsiveContainer>
    </Card>
  );
}

// ── Recent Trips ──────────────────────────────────────────────────────────

function TripRow({ trip, onClick }) {
  const metrics = trip.metrics || {};
  const score = metrics.trip_score ?? "--";
  const scoreColor = typeof score === "number" ? getScoreColor(score) : COLORS.muted;
  const isNight = metrics.is_night;

  return (
    <div
      onClick={() => onClick(trip)}
      style={{
        display: "flex", alignItems: "center", gap: 12,
        padding: "10px 12px", borderRadius: 8,
        cursor: "pointer", transition: "background 0.15s",
        border: `1px solid transparent`,
      }}
      onMouseEnter={(e) => e.currentTarget.style.background = COLORS.surface2}
      onMouseLeave={(e) => e.currentTarget.style.background = "transparent"}
    >
      <div style={{
        width: 40, height: 40, borderRadius: 20,
        background: scoreColor + "22",
        display: "flex", alignItems: "center", justifyContent: "center",
        fontSize: 12, fontWeight: 700, color: scoreColor,
        flexShrink: 0,
      }}>
        {typeof score === "number" ? Math.round(score) : "?"}
      </div>
      <div style={{ flex: 1, minWidth: 0 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span style={{ fontSize: 13, color: COLORS.text, fontWeight: 600 }}>
            {trip.purpose ? trip.purpose.charAt(0).toUpperCase() + trip.purpose.slice(1) : "Trip"}
          </span>
          {isNight && <span title="Night trip" style={{ fontSize: 12 }}>🌙</span>}
        </div>
        <div style={{ fontSize: 11, color: COLORS.textMuted }}>
          {fmt.date(trip.start_time)} · {fmt.time(trip.start_time)}
        </div>
      </div>
      <div style={{ textAlign: "right", flexShrink: 0 }}>
        <div style={{ fontSize: 12, color: COLORS.text, fontWeight: 600 }}>
          {fmt.km(metrics.distance_km)}
        </div>
        <div style={{ fontSize: 11, color: COLORS.textMuted }}>
          {fmt.duration(metrics.duration_minutes)}
        </div>
      </div>
    </div>
  );
}

// ── Trip Detail Modal ─────────────────────────────────────────────────────

function TripDetailModal({ trip, onClose }) {
  if (!trip) return null;
  const metrics = trip.metrics || {};
  const events = trip.events || [];

  const eventCounts = events.reduce((acc, e) => {
    acc[e.event_type] = (acc[e.event_type] || 0) + 1;
    return acc;
  }, {});

  const radarData = [
    { subject: "Speed", value: Math.round((1 - Math.min((metrics.time_over_limit_pct || 0) / 30, 1)) * 100) },
    { subject: "Braking", value: Math.round((1 - Math.min((metrics.hard_brakes_per_100km || 0) / 10, 1)) * 100) },
    { subject: "Cornering", value: Math.round((1 - Math.min((metrics.sharp_turns_per_100km || 0) / 10, 1)) * 100) },
    { subject: "Acceleration", value: Math.round((1 - Math.min((metrics.rapid_accel_per_100km || 0) / 10, 1)) * 100) },
    { subject: "Smoothness", value: Math.round((metrics.smoothness_score || 0) * 100) },
  ];

  return (
    <div style={{
      position: "fixed", inset: 0, background: "rgba(0,0,0,0.7)",
      display: "flex", alignItems: "center", justifyContent: "center",
      zIndex: 1000, padding: "1rem",
    }}
      onClick={(e) => e.target === e.currentTarget && onClose()}
    >
      <div style={{
        background: COLORS.surface, borderRadius: 16,
        border: `1px solid ${COLORS.border}`,
        width: "100%", maxWidth: 640, maxHeight: "90vh", overflow: "auto",
        padding: "1.5rem",
      }}>
        <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 16 }}>
          <div>
            <h2 style={{ color: COLORS.text, fontWeight: 800, fontSize: 18 }}>Trip Detail</h2>
            <p style={{ color: COLORS.textMuted, fontSize: 12 }}>
              {fmt.date(trip.start_time)} at {fmt.time(trip.start_time)}
            </p>
          </div>
          <button onClick={onClose} style={{
            background: "none", border: "none", color: COLORS.textMuted,
            fontSize: 20, cursor: "pointer",
          }}>✕</button>
        </div>

        {/* Score */}
        <div style={{
          display: "flex", gap: 16, marginBottom: 16,
          padding: "12px 16px", background: COLORS.surface2, borderRadius: 10,
        }}>
          <div style={{ textAlign: "center" }}>
            <ScoreRing score={Math.round(metrics.trip_score || 0)} size={80} />
          </div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 8, flex: 1 }}>
            {[
              ["Distance", fmt.km(metrics.distance_km)],
              ["Duration", fmt.duration(metrics.duration_minutes)],
              ["Avg Speed", metrics.avg_speed_kmh ? `${Math.round(metrics.avg_speed_kmh)} km/h` : "--"],
              ["Max Speed", metrics.max_speed_kmh ? `${Math.round(metrics.max_speed_kmh)} km/h` : "--"],
              ["Over Limit", fmt.pct(metrics.time_over_limit_pct)],
              ["Weather", metrics.weather || "clear"],
            ].map(([label, val]) => (
              <div key={label}>
                <p style={{ fontSize: 10, color: COLORS.textMuted }}>{label}</p>
                <p style={{ fontSize: 13, color: COLORS.text, fontWeight: 600 }}>{val}</p>
              </div>
            ))}
          </div>
        </div>

        {/* Radar Chart */}
        <div style={{ marginBottom: 16 }}>
          <h4 style={{ color: COLORS.text, fontSize: 13, fontWeight: 600, marginBottom: 8 }}>
            Driving Performance
          </h4>
          <ResponsiveContainer width="100%" height={200}>
            <RadarChart data={radarData}>
              <PolarGrid stroke={COLORS.surface2} />
              <PolarAngleAxis dataKey="subject" tick={{ fill: COLORS.textMuted, fontSize: 11 }} />
              <PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
              <Radar name="Score" dataKey="value" stroke={COLORS.primary} fill={COLORS.primary} fillOpacity={0.3} />
            </RadarChart>
          </ResponsiveContainer>
        </div>

        {/* Events */}
        {events.length > 0 && (
          <div>
            <h4 style={{ color: COLORS.text, fontSize: 13, fontWeight: 600, marginBottom: 8 }}>
              Driving Events ({events.length})
            </h4>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 12 }}>
              {Object.entries(eventCounts).map(([type, count]) => (
                <span key={type} style={{
                  fontSize: 11, background: COLORS.danger + "22", color: COLORS.danger,
                  borderRadius: 4, padding: "3px 8px", border: `1px solid ${COLORS.danger}44`,
                }}>
                  {type.replace(/_/g, " ")} ×{count}
                </span>
              ))}
            </div>
            <div style={{ maxHeight: 160, overflow: "auto" }}>
              {events.slice(0, 10).map((e, i) => (
                <div key={i} style={{
                  display: "flex", gap: 10, padding: "6px 0",
                  borderBottom: `1px solid ${COLORS.border}`, fontSize: 11,
                }}>
                  <span style={{
                    color: COLORS.danger, fontWeight: 700, flexShrink: 0,
                  }}>{e.event_type?.replace(/_/g, " ")}</span>
                  <span style={{ color: COLORS.textMuted }}>
                    {fmt.time(e.timestamp)} · Severity {Math.round((e.severity || 0) * 100)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// ── Premium Projection Chart ───────────────────────────────────────────────

function PremiumProjectionChart({ projections }) {
  if (!projections?.length) return null;

  return (
    <Card>
      <h3 style={{ color: COLORS.text, fontWeight: 700, marginBottom: 16, fontSize: 14 }}>
        Premium Improvement Scenarios
      </h3>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={projections} margin={{ top: 4, right: 8, bottom: 40, left: -10 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={COLORS.surface2} />
          <XAxis
            dataKey="label"
            tick={{ fill: COLORS.textMuted, fontSize: 10 }}
            angle={-25}
            textAnchor="end"
          />
          <YAxis tick={{ fill: COLORS.textMuted, fontSize: 10 }} />
          <Tooltip
            contentStyle={{ background: COLORS.surface2, border: "none", borderRadius: 8, fontSize: 12 }}
            formatter={(v) => [`$${v.toFixed(2)}`, "Monthly"]}
          />
          <Bar dataKey="monthly_premium" radius={[4, 4, 0, 0]}>
            {projections.map((entry, i) => (
              <Cell key={i} fill={i === 0 ? COLORS.primary : COLORS.success} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </Card>
  );
}

// ── Achievements Panel ────────────────────────────────────────────────────

function AchievementsPanel({ achievementsData }) {
  if (!achievementsData) return <Card><Spinner /></Card>;

  const { points, level, all_badges = [] } = achievementsData;
  const earned = all_badges.filter((b) => b.earned);
  const pending = all_badges.filter((b) => !b.earned);

  return (
    <Card>
      {/* Level */}
      <div style={{
        display: "flex", alignItems: "center", gap: 12, marginBottom: 16,
        padding: "12px", background: COLORS.surface2, borderRadius: 10,
      }}>
        <div style={{
          width: 48, height: 48, borderRadius: 24,
          background: `linear-gradient(135deg, ${COLORS.primary}, ${COLORS.accent})`,
          display: "flex", alignItems: "center", justifyContent: "center",
          fontSize: 18, fontWeight: 800, color: "#fff",
        }}>
          {level?.level || 1}
        </div>
        <div style={{ flex: 1 }}>
          <p style={{ fontSize: 14, color: COLORS.text, fontWeight: 700 }}>
            {level?.name || "Learner"}
          </p>
          <p style={{ fontSize: 11, color: COLORS.textMuted }}>
            {points?.toLocaleString()} points
            {level?.points_to_next > 0 ? ` · ${level.points_to_next} to next level` : ""}
          </p>
          {level?.next_level && (
            <div style={{
              height: 4, background: COLORS.border, borderRadius: 2, marginTop: 6, overflow: "hidden",
            }}>
              <div style={{
                height: "100%", width: `${(level.progress_to_next || 0) * 100}%`,
                background: `linear-gradient(90deg, ${COLORS.primary}, ${COLORS.accent})`,
                transition: "width 0.8s ease",
              }} />
            </div>
          )}
        </div>
      </div>

      {/* Earned badges */}
      {earned.length > 0 && (
        <div style={{ marginBottom: 12 }}>
          <p style={{ fontSize: 11, color: COLORS.textMuted, marginBottom: 8 }}>Earned</p>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
            {earned.map((b) => (
              <div key={b.achievement_id}
                title={b.description}
                style={{
                  background: COLORS.primary + "22", border: `1px solid ${COLORS.primary}44`,
                  borderRadius: 8, padding: "6px 10px", textAlign: "center",
                }}>
                <div style={{ fontSize: 20 }}>{b.icon}</div>
                <div style={{ fontSize: 10, color: COLORS.primary, fontWeight: 600, marginTop: 2 }}>
                  {b.name}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* In-progress */}
      {pending.slice(0, 3).map((b) => (
        <div key={b.achievement_id} style={{ marginBottom: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 3 }}>
            <span style={{ fontSize: 14 }}>{b.icon}</span>
            <span style={{ fontSize: 12, color: COLORS.textMuted, flex: 1 }}>{b.name}</span>
            <span style={{ fontSize: 11, color: COLORS.textMuted }}>
              {Math.round((b.progress || 0) * 100)}%
            </span>
          </div>
          <div style={{ height: 3, background: COLORS.surface2, borderRadius: 2, overflow: "hidden" }}>
            <div style={{
              height: "100%", width: `${(b.progress || 0) * 100}%`,
              background: COLORS.accent, borderRadius: 2,
            }} />
          </div>
        </div>
      ))}
    </Card>
  );
}

// ── Leaderboard ────────────────────────────────────────────────────────────

function Leaderboard({ data }) {
  if (!data) return <Card><Spinner /></Card>;

  return (
    <Card>
      <h3 style={{ color: COLORS.text, fontWeight: 700, marginBottom: 12, fontSize: 14 }}>
        🏆 Leaderboard
      </h3>
      {data.map((entry, i) => (
        <div key={entry.user_id} style={{
          display: "flex", alignItems: "center", gap: 10,
          padding: "8px 0",
          borderBottom: i < data.length - 1 ? `1px solid ${COLORS.border}` : "none",
        }}>
          <div style={{
            width: 24, fontWeight: 800, fontSize: 13,
            color: i === 0 ? COLORS.accent : i === 1 ? "#94a3b8" : i === 2 ? "#b45309" : COLORS.textMuted,
            textAlign: "center",
          }}>
            {i === 0 ? "🥇" : i === 1 ? "🥈" : i === 2 ? "🥉" : `#${i + 1}`}
          </div>
          <div style={{ flex: 1 }}>
            <p style={{ fontSize: 13, color: COLORS.text, fontWeight: 600 }}>
              {entry.display_name}
            </p>
            <p style={{ fontSize: 10, color: COLORS.textMuted }}>
              {entry.trip_count} trips
            </p>
          </div>
          <div style={{
            fontSize: 13, fontWeight: 700,
            color: getScoreColor(fmt.score(entry.risk_score)),
          }}>
            {fmt.score(entry.risk_score)}
          </div>
        </div>
      ))}
    </Card>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Login Screen
// ─────────────────────────────────────────────────────────────────────────────

function LoginScreen({ onLogin }) {
  const [email, setEmail] = useState("test@example.com");
  const [password, setPassword] = useState("password");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [demoUsers, setDemoUsers] = useState([]);

  useEffect(() => {
    api.getDemoUsers().then((d) => setDemoUsers(d.demo_users || [])).catch(() => {});
  }, []);

  const handleSubmit = async () => {
    setLoading(true);
    setError("");
    try {
      const res = await api.login(email, password);
      localStorage.setItem("token", res.access_token);
      onLogin(res);
    } catch (e) {
      setError(e.message || "Login failed");
    } finally {
      setLoading(false);
    }
  };

  const inputStyle = {
    width: "100%", padding: "10px 14px", background: COLORS.surface2,
    border: `1px solid ${COLORS.border}`, borderRadius: 8,
    color: COLORS.text, fontSize: 14, boxSizing: "border-box",
    outline: "none",
  };

  return (
    <div style={{
      minHeight: "100vh", background: COLORS.bg,
      display: "flex", alignItems: "center", justifyContent: "center",
      padding: "1rem",
    }}>
      <div style={{
        width: "100%", maxWidth: 380,
        background: COLORS.surface, borderRadius: 16,
        border: `1px solid ${COLORS.border}`, padding: "2rem",
      }}>
        <div style={{ textAlign: "center", marginBottom: 28 }}>
          <div style={{ fontSize: 40, marginBottom: 8 }}>🛡️</div>
          <h1 style={{ color: COLORS.text, fontWeight: 800, fontSize: 22, marginBottom: 4 }}>
            DriveSafe AI
          </h1>
          <p style={{ color: COLORS.textMuted, fontSize: 13 }}>
            Usage-Based Insurance Platform
          </p>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <input
            style={inputStyle} value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="Email" type="email"
          />
          <input
            style={inputStyle} value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="Password" type="password"
          />

          {error && (
            <p style={{ color: COLORS.danger, fontSize: 12, textAlign: "center" }}>{error}</p>
          )}

          <button
            onClick={handleSubmit} disabled={loading}
            style={{
              background: COLORS.primary, color: "#fff", border: "none",
              borderRadius: 8, padding: "11px", fontWeight: 700, fontSize: 14,
              cursor: loading ? "not-allowed" : "pointer", opacity: loading ? 0.7 : 1,
              transition: "opacity 0.2s",
            }}
          >
            {loading ? "Signing In…" : "Sign In"}
          </button>
        </div>

        {demoUsers.length > 0 && (
          <div style={{ marginTop: 20 }}>
            <p style={{ fontSize: 11, color: COLORS.textMuted, textAlign: "center", marginBottom: 8 }}>
              Demo Accounts
            </p>
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {demoUsers.map((u) => (
                <button key={u.email}
                  onClick={() => { setEmail(u.email); setPassword(u.password); }}
                  style={{
                    background: COLORS.surface2, border: `1px solid ${COLORS.border}`,
                    borderRadius: 6, padding: "7px 12px", color: COLORS.textMuted,
                    fontSize: 11, cursor: "pointer", textAlign: "left",
                  }}
                >
                  <span style={{ color: COLORS.text, fontWeight: 600 }}>{u.email}</span>
                  {" · "}{u.persona}
                </button>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// Main Dashboard
// ─────────────────────────────────────────────────────────────────────────────

const TABS = [
  { id: "overview", label: "Overview", icon: "📊" },
  { id: "trips", label: "Trips", icon: "🚗" },
  { id: "insights", label: "Insights", icon: "💡" },
  { id: "rewards", label: "Rewards", icon: "🏆" },
];

function Dashboard({ user, onLogout }) {
  const [activeTab, setActiveTab] = useState("overview");
  const [dashData, setDashData] = useState(null);
  const [trips, setTrips] = useState([]);
  const [scoreHistory, setScoreHistory] = useState([]);
  const [projections, setProjections] = useState([]);
  const [achievements, setAchievements] = useState(null);
  const [leaderboard, setLeaderboard] = useState(null);
  const [selectedTrip, setSelectedTrip] = useState(null);
  const [loading, setLoading] = useState(true);
  const [simulating, setSimulating] = useState(false);

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [dash, tripRes, hist, proj, ach, lb] = await Promise.allSettled([
        api.getDashboard(),
        api.getTrips(20, 30),
        api.getScoreHistory(90),
        api.getPremiumProjection(),
        api.getAchievements(),
        api.getLeaderboard(),
      ]);

      if (dash.status === "fulfilled") setDashData(dash.value);
      if (tripRes.status === "fulfilled") setTrips(tripRes.value.trips || []);
      if (hist.status === "fulfilled") setScoreHistory(hist.value.history || []);
      if (proj.status === "fulfilled") setProjections(proj.value.projections || []);
      if (ach.status === "fulfilled") setAchievements(ach.value);
      if (lb.status === "fulfilled") setLeaderboard(lb.value.leaderboard || []);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { loadData(); }, [loadData]);

  const handleSimulate = async () => {
    setSimulating(true);
    try {
      await api.simulateTrips(7);
      await loadData();
    } finally {
      setSimulating(false);
    }
  };

  const score = dashData?.current_risk_score;
  const premium = dashData?.current_premium;
  const stats = dashData?.stats || {};
  const safeScore = score ? fmt.score(score.risk_score) : "--";

  return (
    <div style={{ minHeight: "100vh", background: COLORS.bg, color: COLORS.text }}>
      {/* Header */}
      <header style={{
        background: COLORS.surface,
        borderBottom: `1px solid ${COLORS.border}`,
        padding: "0 1.5rem",
        position: "sticky", top: 0, zIndex: 100,
      }}>
        <div style={{
          maxWidth: 1100, margin: "0 auto",
          display: "flex", alignItems: "center", height: 56, gap: 16,
        }}>
          <span style={{ fontSize: 22 }}>🛡️</span>
          <span style={{ fontWeight: 800, fontSize: 16, color: COLORS.text }}>DriveSafe AI</span>

          <div style={{ flex: 1 }} />

          {/* Quick stats */}
          <div style={{ display: "flex", gap: 16, alignItems: "center" }}>
            {score && (
              <div style={{ textAlign: "center" }}>
                <div style={{ fontSize: 11, color: COLORS.textMuted }}>Safety</div>
                <div style={{ fontSize: 15, fontWeight: 800, color: getScoreColor(safeScore) }}>
                  {safeScore}
                </div>
              </div>
            )}
            {premium && (
              <div style={{ textAlign: "center" }}>
                <div style={{ fontSize: 11, color: COLORS.textMuted }}>Monthly</div>
                <div style={{ fontSize: 15, fontWeight: 800, color: COLORS.primary }}>
                  {fmt.money(premium.final_premium)}
                </div>
              </div>
            )}
          </div>

          <button
            onClick={handleSimulate} disabled={simulating}
            title="Simulate 7 more days of driving"
            style={{
              background: COLORS.surface2, border: `1px solid ${COLORS.border}`,
              borderRadius: 6, padding: "5px 10px", color: COLORS.textMuted,
              fontSize: 11, cursor: "pointer",
            }}
          >
            {simulating ? "⏳" : "⚡ Simulate"}
          </button>

          <button
            onClick={onLogout}
            style={{
              background: "none", border: `1px solid ${COLORS.border}`,
              borderRadius: 6, padding: "5px 10px", color: COLORS.textMuted,
              fontSize: 11, cursor: "pointer",
            }}
          >
            Sign Out
          </button>
        </div>

        {/* Tabs */}
        <div style={{ display: "flex", gap: 0, borderTop: `1px solid ${COLORS.border}` }}>
          {TABS.map((tab) => (
            <button key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              style={{
                background: "none", border: "none",
                borderBottom: activeTab === tab.id
                  ? `2px solid ${COLORS.primary}` : "2px solid transparent",
                padding: "10px 16px", color: activeTab === tab.id ? COLORS.primary : COLORS.textMuted,
                fontSize: 12, fontWeight: 600, cursor: "pointer",
                transition: "all 0.15s",
              }}
            >
              {tab.icon} {tab.label}
            </button>
          ))}
        </div>
      </header>

      {/* Content */}
      <main style={{ maxWidth: 1100, margin: "0 auto", padding: "1.5rem 1rem" }}>
        {loading ? (
          <Spinner />
        ) : (
          <>
            {/* ── OVERVIEW TAB ── */}
            {activeTab === "overview" && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "1rem" }}>
                {/* Stats row */}
                <div style={{ gridColumn: "1 / -1", display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12 }}>
                  {[
                    { label: "Safety Score", value: safeScore, sub: score?.risk_tier ? fmt.tier(score.risk_tier) : "", color: getScoreColor(safeScore) },
                    { label: "Monthly Premium", value: premium ? fmt.money(premium.final_premium) : "--", sub: "current period", color: COLORS.primary },
                    { label: "Trips (30d)", value: stats.total_trips_30d ?? "--", sub: "recorded trips", color: COLORS.accent },
                    { label: "Distance (30d)", value: fmt.km(stats.total_distance_30d_km), sub: "total driven", color: COLORS.textMuted },
                  ].map((s) => (
                    <Card key={s.label} style={{ textAlign: "center" }}>
                      <p style={{ fontSize: 11, color: COLORS.textMuted, marginBottom: 4 }}>{s.label}</p>
                      <p style={{ fontSize: 26, fontWeight: 800, color: s.color, letterSpacing: "-0.5px" }}>
                        {s.value}
                      </p>
                      <p style={{ fontSize: 10, color: COLORS.textMuted }}>{s.sub}</p>
                    </Card>
                  ))}
                </div>

                <ScoreOverview scoreData={score} />
                <PremiumCard premium={premium} />
                <div style={{ gridColumn: "1 / -1" }}>
                  <ScoreTrendChart history={scoreHistory} />
                </div>
              </div>
            )}

            {/* ── TRIPS TAB ── */}
            {activeTab === "trips" && (
              <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr", gap: "1rem" }}>
                <Card>
                  <h3 style={{ color: COLORS.text, fontWeight: 700, marginBottom: 12, fontSize: 14 }}>
                    Recent Trips
                  </h3>
                  {trips.length === 0 ? (
                    <p style={{ color: COLORS.textMuted, fontSize: 13 }}>
                      No trips recorded yet. Click ⚡ Simulate to generate test data.
                    </p>
                  ) : (
                    trips.map((t, i) => (
                      <TripRow key={t.trip_id || i} trip={t} onClick={setSelectedTrip} />
                    ))
                  )}
                </Card>

                <div>
                  {/* Trip summary stats */}
                  {trips.length > 0 && (
                    <Card style={{ marginBottom: "1rem" }}>
                      <h4 style={{ color: COLORS.text, fontSize: 13, fontWeight: 700, marginBottom: 12 }}>
                        30-Day Summary
                      </h4>
                      {[
                        ["Avg Trip Score", `${Math.round(trips.reduce((a, t) => a + (t.metrics?.trip_score || 0), 0) / trips.length)}/100`],
                        ["Total Distance", fmt.km(trips.reduce((a, t) => a + (t.metrics?.distance_km || 0), 0))],
                        ["Night Trips", `${trips.filter(t => t.metrics?.is_night).length} trips`],
                        ["Hard Brakes", `${trips.reduce((a, t) => a + (t.hard_brakes || 0), 0)} total`],
                      ].map(([label, val]) => (
                        <div key={label} style={{
                          display: "flex", justifyContent: "space-between",
                          padding: "6px 0", borderBottom: `1px solid ${COLORS.border}`, fontSize: 12,
                        }}>
                          <span style={{ color: COLORS.textMuted }}>{label}</span>
                          <span style={{ color: COLORS.text, fontWeight: 600 }}>{val}</span>
                        </div>
                      ))}
                    </Card>
                  )}
                </div>
              </div>
            )}

            {/* ── INSIGHTS TAB ── */}
            {activeTab === "insights" && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "1rem" }}>
                <div style={{ gridColumn: "1 / -1" }}>
                  <ScoreTrendChart history={scoreHistory} />
                </div>
                <PremiumProjectionChart projections={projections} />
                <Card>
                  <h3 style={{ color: COLORS.text, fontWeight: 700, marginBottom: 12, fontSize: 14 }}>
                    Potential Savings
                  </h3>
                  {projections.map((p, i) => (
                    <div key={p.label} style={{
                      padding: "8px 0",
                      borderBottom: i < projections.length - 1 ? `1px solid ${COLORS.border}` : "none",
                    }}>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 2 }}>
                        <span style={{ fontSize: 12, color: COLORS.text, fontWeight: 600 }}>{p.label}</span>
                        <span style={{ fontSize: 12, color: i === 0 ? COLORS.textMuted : COLORS.success, fontWeight: 700 }}>
                          {i === 0 ? fmt.money(p.monthly_premium) : `-${fmt.money(Math.abs(p.savings_vs_current))}/mo`}
                        </span>
                      </div>
                      <p style={{ fontSize: 10, color: COLORS.textMuted }}>{p.description}</p>
                    </div>
                  ))}
                </Card>

                {/* Model breakdown */}
                {score?.model_predictions?.length > 0 && (
                  <Card style={{ gridColumn: "1 / -1" }}>
                    <h3 style={{ color: COLORS.text, fontWeight: 700, marginBottom: 12, fontSize: 14 }}>
                      ML Model Ensemble Breakdown
                    </h3>
                    <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 8 }}>
                      {score.model_predictions.map((m) => {
                        const s = Math.round((1 - m.risk_score) * 100);
                        return (
                          <div key={m.model_name} style={{
                            textAlign: "center", padding: "10px 8px",
                            background: COLORS.surface2, borderRadius: 8,
                          }}>
                            <div style={{ fontSize: 18, fontWeight: 800, color: getScoreColor(s) }}>{s}</div>
                            <div style={{ fontSize: 10, color: COLORS.textMuted, marginTop: 2 }}>
                              {m.model_name?.replace(/_/g, " ")}
                            </div>
                            <div style={{ fontSize: 9, color: COLORS.textMuted }}>
                              w={((m.weight || 0.2) * 100).toFixed(0)}%
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </Card>
                )}
              </div>
            )}

            {/* ── REWARDS TAB ── */}
            {activeTab === "rewards" && (
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "1rem" }}>
                <AchievementsPanel achievementsData={achievements} />
                <Leaderboard data={leaderboard} />
              </div>
            )}
          </>
        )}
      </main>

      {/* Trip Detail Modal */}
      {selectedTrip && (
        <TripDetailModal trip={selectedTrip} onClose={() => setSelectedTrip(null)} />
      )}

      <style>{`
        @keyframes spin { to { transform: rotate(360deg); } }
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: 'Inter', system-ui, -apple-system, sans-serif; }
        @media (max-width: 600px) {
          .grid-2 { grid-template-columns: 1fr !important; }
        }
        ::-webkit-scrollbar { width: 6px; height: 6px; }
        ::-webkit-scrollbar-track { background: ${COLORS.surface}; }
        ::-webkit-scrollbar-thumb { background: ${COLORS.surface2}; border-radius: 3px; }
      `}</style>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
// App Root
// ─────────────────────────────────────────────────────────────────────────────

export default function App() {
  const [authUser, setAuthUser] = useState(null);

  useEffect(() => {
    // Check for existing token
    const token = localStorage.getItem("token");
    if (token) {
      // Attempt to load dashboard to verify token
      api.getDashboard()
        .then((d) => setAuthUser(d.user))
        .catch(() => localStorage.removeItem("token"));
    }
  }, []);

  const handleLogin = (res) => {
    setAuthUser({ user_id: res.user_id, full_name: res.full_name });
  };

  const handleLogout = () => {
    localStorage.removeItem("token");
    setAuthUser(null);
  };

  if (!authUser) {
    return <LoginScreen onLogin={handleLogin} />;
  }

  return <Dashboard user={authUser} onLogout={handleLogout} />;
}
