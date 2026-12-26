"""Training load for planning: fitness (CTL) / fatigue (ATL) projections and the weekly load targets.

Weekly targets are one linear program over every week of the plan (scipy HiGHS, milliseconds).
With a week's TSS spread evenly over its days, CTL and ATL on every day are linear in the weekly
totals, so the constraints are exact for that spread:

* loading weeks (base / build): CTL rises at least min_ramp a week (soft) and at most the week's
  step of the min -> max staircase (hard); specialty holds 0..+1, maintenance -0.5..+0.5
* the last loading week of a block is capped like the others (2026-12-01: no push week - a recovery week
  coming is no reason to overshoot; keep every week within the ramp and don't overload anyone)
* weekly load grows at most 15 % on the last loading week
* recovery weeks: at most 70 % of a steady week's load (7 x CTL; about 40 % under the loading weeks); a recovery phase 50 %
* each week within your hours: the planned days' availability and the weekly cap, at
  MAX_TSS_PER_HOUR (43 TSS an hour)
* races: TSB on race morning +10..+25 for an A race, >= -5 for a B race (soft) - the taper falls out
Objective: the highest CTL on your A races' days (weighted 10) and at the end of the plan. Taper weeks
(a race in the week, or an A race next week) have no minimum ramp, so fitness may dip to get fresh.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.signal import lfilter

MAX_TSS_PER_HOUR = 43.0          # a mostly-easy week with two interval days (what the planned weeks reach)
RECOVERY_SHARE = 0.7          # of a steady week (7 x CTL) in a recovery week
RECOVERY_PHASE_SHARE = 0.5
TSS_GROWTH = 1.15             # weekly load (per day) vs the last loading week
TSB_A = (10.0, 25.0)          # race-morning form for an A race
TSB_B = -5.0                  # B race: a mini-taper (2-3 easier days), not a fresh week
PENALTY_RAMP, PENALTY_TSB = 10.0, 100.0
WEIGHT_RACE_CTL, WEIGHT_END_CTL = 10.0, 1.0


class VolumeRamp:
    """How much more than you have been riding the plan may ask, from your recent weeks: a week at most GROWTH
    above the average week of the last LOOKBACK_WEEKS (before this one), one more GROWTH after each loading week
    ahead (a recovery week or phase adds none: the week after it is at most GROWTH above the last loading week);
    one day's riding the same way from the longest day of those weeks. Each re-plan starts again from what you
    rode. Without any history: no limit. `start_hours`: the week to start from when it's more than that average
    (the plan setting plan_starting_hours: what you know you can ride already).
    `hold_until`: through a slump, its restart or a watch (readiness.Slump "hold_days") the weeks starting before it
    are held at what you rode (no growth) and the build-up after it starts from there - start_hours doesn't apply
    (2026-12-15: it had kept a falling rider's plan at the setting's hours); `ride_share` of the longest recent day
    caps a day (the restart's shorter long ride). `floor_hours`: a held week is never under it (a share of your usual
    from before the slide, readiness.SlumpCause), or each low week would lower the next."""
    GROWTH = 0.10
    LOOKBACK_WEEKS = 4
    MIN_WEEK_H = 3.0         # after a break: never below this a week ...
    MIN_RIDE_H = 1.5         # ... or a day

    def __init__(self, daily: pd.DataFrame, today: pd.Timestamp, days: pd.DataFrame | None = None,
                 start_hours: float = 0.0, hold_until: pd.Timestamp | None = None, ride_share: float = 1.0,
                 floor_hours: float = 0.0):
        """days: the plan's day table (Season.day_table: type, recovery) - which weeks ahead are loading weeks;
        without it every week is."""
        self.start = self.monday(today)                       # this week's Monday
        self.hold_until = None if hold_until is None else pd.Timestamp(hold_until).normalize()
        if self.hold_until is not None:
            start_hours = floor_hours
        self.growth_weeks = None
        if days is not None and len(days):
            monday = days.index - pd.to_timedelta(days.index.day_of_week, unit="D")
            load = (~days["recovery"].astype(bool) & days["type"].ne("recovery")).groupby(monday).first()
            if self.hold_until is not None:
                load &= load.index >= self.hold_until          # held weeks add no growth
            self.growth_weeks = 1 + load.cumsum().shift(fill_value=0).astype(int)   # 1 + loading weeks before
        past = daily.loc[self.start - pd.Timedelta(weeks=self.LOOKBACK_WEEKS): self.start - pd.Timedelta(days=1)]
        if not len(past):
            self.week_h = self.ride_h = float("inf")
            if start_hours > 0:
                self.week_h = start_hours
            return
        weeks = min(self.LOOKBACK_WEEKS, max(1.0, (past.index[-1] - past.index[0]).days / 7 + 1 / 7))
        ride = past["ride_hours"] if "ride_hours" in past else past["hours"]
        self.week_h = max(self.MIN_WEEK_H, start_hours, float(past["hours"].sum()) / weeks)
        self.ride_h = max(self.MIN_RIDE_H, ride_share * float(ride.max()))

    @staticmethod
    def monday(d: pd.Timestamp) -> pd.Timestamp:
        d = pd.Timestamp(d).normalize()
        return d - pd.Timedelta(days=d.weekday())

    def held(self, d: pd.Timestamp) -> bool:
        """the week of `d` starts before hold_until: held at what you rode"""
        return self.hold_until is not None and self.monday(d) < self.hold_until

    def steps(self, d: pd.Timestamp) -> int:
        """steps of growth by the week of `d`: 1 this week, one more after each loading week; 0 in a held week."""
        if self.held(d):
            return 0
        monday = self.monday(d)
        if self.growth_weeks is not None and monday in self.growth_weeks.index:
            return int(self.growth_weeks[monday])
        first = self.start if self.hold_until is None else \
            max(self.start, self.monday(self.hold_until + pd.Timedelta(days=6)))     # the first week not held
        return max(0, (monday - first).days // 7) + 1

    def week_cap(self, d: pd.Timestamp) -> float:
        """most hours for the week of `d`."""
        return self.week_h * (1 + self.GROWTH) ** self.steps(d)

    def week_steady(self, d: pd.Timestamp) -> float:
        """the hours the week of `d` should reach: what you have been riding, +GROWTH after each loading week
        (one step below `week_cap`) - steady growth of time on the bike; a held week what you rode."""
        return self.week_h * (1 + self.GROWTH) ** max(self.steps(d) - 1, 0)

    def ride_cap(self, d: pd.Timestamp) -> float:
        """most minutes of riding on day `d`."""
        return 60 * self.ride_h * (1 + self.GROWTH) ** self.steps(d)

    HISTORY_WEEKS = 52       # the history the settings' "0 = from your history" look at

    @classmethod
    def history(cls, daily: pd.DataFrame, today: pd.Timestamp) -> pd.DataFrame:
        """the whole weeks (Monday-Sunday) of the last HISTORY_WEEKS before this week: hours and TSS each."""
        start = (today - pd.Timedelta(days=today.weekday())).normalize()
        past = daily.loc[start - pd.Timedelta(weeks=cls.HISTORY_WEEKS): start - pd.Timedelta(days=1)]
        cols = [c for c in ("hours", "tss") if c in past]
        return past[cols].resample("W-SUN").sum() if len(past) else past[cols]

    @classmethod
    def usual_hours(cls, daily: pd.DataFrame, today: pd.Timestamp) -> float | None:
        """hours per week from your history (the plan setting hours_per_week = 0): the most you averaged over
        LOOKBACK_WEEKS weeks in a row in the last HISTORY_WEEKS - what you have shown you can fit in - rounded down
        to the half hour; None with fewer weeks than that."""
        w = cls.history(daily, today)
        if len(w) < cls.LOOKBACK_WEEKS or "hours" not in w:
            return None
        best = float(w["hours"].rolling(cls.LOOKBACK_WEEKS).mean().max())
        return float(max(cls.MIN_WEEK_H, np.floor(2 * best) / 2))

    @classmethod
    def carried_hours(cls, daily: pd.DataFrame, today: pd.Timestamp) -> float | None:
        """the hours a week your fitness now carries (plan_starting_hours = 0): today's CTL as weekly TSS, at your
        usual TSS an hour of the last HISTORY_WEEKS. After a break CTL fades over weeks while the hours dropped at
        once, so the build-up restarts near what you can still ride instead of from the break's weeks. None without
        CTL or riding."""
        w = cls.history(daily, today)
        if "ctl" not in daily or not len(w) or "tss" not in w or float(w["hours"].sum()) <= 0:
            return None
        ctl = daily.loc[:today - pd.Timedelta(days=1), "ctl"].dropna()
        tph = float(w["tss"].sum()) / float(w["hours"].sum())
        return round(7 * float(ctl.iloc[-1]) / tph, 1) if len(ctl) and tph > 0 else None


class RampRange:
    """How fast your fitness may build, in CTL points a week, from your climbs and falls (models.climb_review /
    fall_review: results' climb_review.climbs, fall_review.falls and .tests) where there are enough of them, else
    the usual guidance:
    - bottom: the overall rate of the climbs that brought gains (their lower quartile);
    - top: below the steepest 4 weeks of the climbs that ran into an unplanned fall (illness / overreaching) - only
      when the fall review found steeper climbs went with unplanned falls; otherwise those ramps were as steep as
      the safe ones and say nothing about a limit. The plan then uses the ramp you sustained without a bad fall.
    A climb's steep ramp is its steepest 4 weeks (its overall rate when it's shorter). `flag` marks the plan's weeks
    outside the range ("slow" / "fast"); n = 1 and observational: a hint, not a rule."""
    USUAL = (1.5, 5.0)       # below ~1.5 a week fitness barely moves; ~5+ for weeks on end is an aggressive build
    GAIN_PCT = 2.0           # bottom: climbs that gained at least this much CP (%, the model's) ...
    MIN_CLIMBS = 5           # ... at least this many of them; the bottom at their LO_QUANTILE
    LO_QUANTILE = 0.25
    # top: the climbs that ran into an unplanned fall, when steepness and unplanned falls are linked (the fall
    # review's test below Q_LINK). With MIN_BREAKS of them above the bottom, the top sits at their BREAK_QUANTILE
    MIN_BREAKS = 3
    BREAK_QUANTILE = 0.25
    Q_LINK = 0.1             # the fall review's false-discovery rate for "steeper -> more unplanned falls"
    SUSTAIN_QUANTILE = 0.75  # sustained: this quantile of the steep ramps of climbs without an unplanned fall after

    def __init__(self, climbs: list[dict] | None = None, falls: list[dict] | None = None, linked: bool = False):
        """climbs: ClimbReview's rows (end, per_week, steep_4w, climb, cp_per_ctl); falls: FallReview's (climb_end,
        unplanned) - each fall carries the end of the climb before it; linked: the fall review found steeper climbs
        went with unplanned falls (`linked_in`)."""
        C = pd.DataFrame(climbs or [], columns=["end", "per_week", "steep_4w", "climb", "cp_per_ctl"])
        F = pd.DataFrame(falls or [], columns=["climb_end", "unplanned"])
        ramp, rate = self.ramp_of(C), pd.to_numeric(C["per_week"], errors="coerce")
        gain = pd.to_numeric(C["cp_per_ctl"], errors="coerce") * pd.to_numeric(C["climb"], errors="coerce")
        self.lo, self.hi = self.USUAL
        self.lo_learned = self.hi_learned = False
        self.hi_from = ""
        self.linked = linked
        gained = rate[(gain >= self.GAIN_PCT) & rate.notna()]
        self.gained = len(gained)
        if self.gained >= self.MIN_CLIMBS:
            self.lo, self.lo_learned = float(gained.quantile(self.LO_QUANTILE)), True
        bad_ends = set(F.loc[pd.to_numeric(F["unplanned"], errors="coerce") > 0, "climb_end"].dropna().astype(str))
        bad = C["end"].astype(str).isin(bad_ends)
        r = ramp[bad].dropna().to_numpy(float)
        self.breaks = r[r > self.lo]
        if linked and len(self.breaks) >= self.MIN_BREAKS:
            hi = float(np.quantile(self.breaks, self.BREAK_QUANTILE))
            if hi > self.lo:
                self.hi, self.hi_learned, self.hi_from = hi, True, "breaks"
        safe = ramp[~bad].dropna()
        self.sustained = float(safe.quantile(self.SUSTAIN_QUANTILE)) if len(safe) >= self.MIN_CLIMBS else None

    @staticmethod
    def ramp_of(C: pd.DataFrame) -> pd.Series:
        """each climb's ramp: its steepest 4 weeks, else (shorter than 4 weeks) its overall rate."""
        steep = pd.to_numeric(C["steep_4w"], errors="coerce")
        return steep.fillna(pd.to_numeric(C["per_week"], errors="coerce"))

    @classmethod
    def linked_in(cls, tests: list[dict] | None) -> bool:
        """the fall review's tests (feature, outcome, rho, q) found steeper or faster climbs before unplanned falls."""
        return any(t.get("outcome") == "unplanned" and t.get("feature") in ("steep_4w", "per_week")
                   and (t.get("rho") or 0) > 0 and (t.get("q") if t.get("q") is not None else 1) < cls.Q_LINK
                   for t in tests or [])

    @classmethod
    def of_results(cls, res: dict | None) -> RampRange:
        """from the analysis' results (results.json): its climb and fall reviews."""
        res = res or {}
        fr = res.get("fall_review") or {}
        return cls((res.get("climb_review") or {}).get("climbs"), fr.get("falls"), cls.linked_in(fr.get("tests")))

    PLAN_FALLBACK = (1.5, 2.5)   # the CTL rules' ramp without the history to learn one

    def plan_bounds(self) -> tuple[float, float]:
        """the CTL rules' ramp from your history (the plan settings min_ramp / max_ramp = 0): at least `lo`, from the
        climbs that brought gains; at most `hi` where the climbs that ran into an unplanned fall tell it, else the
        ramp you have sustained without one (no more than USUAL's top without that evidence); PLAN_FALLBACK for what
        history can't tell."""
        lo = self.lo if self.lo_learned else self.PLAN_FALLBACK[0]
        if self.hi_learned:
            hi = self.hi
        elif self.sustained is not None:
            hi = min(self.sustained, self.USUAL[1])
        else:
            hi = self.PLAN_FALLBACK[1]
        return round(float(lo), 1), round(float(max(hi, lo)), 1)

    def to_dict(self) -> dict:
        return {"lo": self.lo, "hi": self.hi, "lo_learned": self.lo_learned, "hi_learned": self.hi_learned,
                "hi_from": self.hi_from, "breaks": len(self.breaks), "gained": self.gained, "sustained": self.sustained,
                "linked": self.linked}

    def flag(self, weeks: list[dict], daily: pd.DataFrame) -> None:
        """Each plan week row gets ramp_4wk (CTL at its end vs 4 weeks before, per week; earlier weeks from
        `daily`) and ramp_flag: "fast" above the range, "slow" below it in a base / build loading week (specialty and
        maintenance hold fitness), else None."""
        if not weeks:
            return
        start = pd.Timestamp(weeks[0]["week"])
        past = daily["ctl"].loc[:start - pd.Timedelta(days=1)].resample("W-SUN").last().iloc[-4:]
        ctl = pd.concat([past.reset_index(drop=True), pd.Series([w["ctl_end"] for w in weeks], dtype=float)],
                        ignore_index=True)
        ramp = ((ctl - ctl.shift(4)) / 4).to_numpy()[len(past):]
        for w, r in zip(weeks, ramp):
            ok = r == r
            w["ramp_4wk"] = round(float(r), 1) if ok else None
            load = w.get("type") in ("base", "build") and not (w.get("recovery") or w.get("taper"))
            w["ramp_flag"] = ("fast" if ok and r > self.hi else "slow" if ok and load and r < self.lo else None)


class LoadModel:
    """Exponentially weighted load: CTL (42 d) and ATL (7 d), as in metrics/load.py."""

    def __init__(self, ctl_days: int = 42, atl_days: int = 7):
        self.k_ctl = 1 - np.exp(-1 / ctl_days)
        self.k_atl = 1 - np.exp(-1 / atl_days)

    def project(self, tss, ctl0: float, atl0: float) -> tuple[np.ndarray, np.ndarray]:
        """CTL and ATL after each day of `tss`, starting from ctl0 / atl0 (one lfilter call each)."""
        t = np.asarray(tss, float)
        out = []
        for k, y0 in ((self.k_ctl, ctl0), (self.k_atl, atl0)):
            y, _ = lfilter([k], [1, k - 1], t, zi=[(1 - k) * y0])
            out.append(y)
        return out[0], out[1]

    @staticmethod
    def ramp_bounds(cfg: dict, phase_type: str, week_in_block: int, build_weeks: int) -> tuple[float, float]:
        """(lowest wanted, highest allowed) CTL change in a loading week of this phase."""
        if phase_type == "specialty":
            return 0.0, 1.0
        if phase_type == "maintenance":
            return -0.5, 0.5
        k = min(week_in_block / max(1, build_weeks - 1), 1.0)
        return cfg["min_ramp"], cfg["min_ramp"] + (cfg["max_ramp"] - cfg["min_ramp"]) * k

    def week_targets(self, weeks: list[dict], ctl0: float, atl0: float, ctl_week0: float) -> dict:
        """Planned TSS per week (the days still to come).

        weeks: per week {"days": planned days, "kind": "load" | "recovery" | "recovery_phase",
        "ramp": (lo, hi), "cap": max TSS, "races": [(planned days before the race, "A" | "B")],
        "taper": bool (optional: no minimum ramp)}.
        ctl0 / atl0: yesterday's values; ctl_week0: CTL at the start of the first week (its ramp
        counts from there). Returns {"tss", "ctl" (end of each week), "ok"}."""
        W = len(weeks)
        if not W:                                       # nothing planned (no phases)
            return {"tss": np.zeros(0), "ctl": np.zeros(0), "ok": True}
        races = [(w, d, p) for w, wk in enumerate(weeks) for d, p in wk["races"] if p in ("A", "B")]
        E = len(races)
        n = 4 * W + 2 * E                              # x, C, A, ramp slack per week; 2 TSB slacks per race
        X, C, A, S, T = 0, W, 2 * W, 3 * W, 4 * W
        days = np.array([wk["days"] for wk in weeks], float)
        ac, aa = 1 - self.k_ctl, 1 - self.k_atl
        # equalities: end-of-week CTL / ATL from the previous week's and this week's load
        eq = np.zeros((2 * W, n))
        beq = np.zeros(2 * W)
        for j, (off, a, y0) in enumerate(((C, ac, ctl0), (A, aa, atl0))):
            an = a ** days
            r = j * W + np.arange(W)
            eq[r, off + np.arange(W)] = 1
            eq[r[1:], off + np.arange(W - 1)] = -an[1:]
            eq[r, X + np.arange(W)] = -(1 - an) / days
            beq[r[0]] = an[0] * y0
        ub, bub = [], []
        last_load = None
        for w, wk in enumerate(weeks):
            prev, const = (C + w - 1, 0.0) if w else (None, ctl_week0)
            if wk["kind"] == "load":
                lo, hi = wk["ramp"]
                r = np.zeros(n)                           # C_w - C_prev <= hi: every loading week, the last too
                r[C + w] = 1
                if prev is not None:
                    r[prev] = -1
                ub.append(r)
                bub.append(hi + const)
                r = np.zeros(n)                           # C_w - C_prev + s_w >= lo (not while tapering)
                if wk.get("taper"):
                    lo = -1e3
                r[C + w], r[S + w] = -1, -1
                if prev is not None:
                    r[prev] = 1
                ub.append(r)
                bub.append(-lo - const)
                if last_load is not None:                 # per-day load grows at most 15 %
                    r = np.zeros(n)
                    r[X + w], r[X + last_load] = 1 / days[w], -TSS_GROWTH / days[last_load]
                    ub.append(r)
                    bub.append(0.0)
                last_load = w
            else:                                         # recovery: a share of a steady week
                share = RECOVERY_SHARE if wk["kind"] == "recovery" else RECOVERY_PHASE_SHARE
                r = np.zeros(n)
                r[X + w] = 1
                if prev is not None:
                    r[prev] = -share * days[w]
                ub.append(r)
                bub.append(share * days[w] * (ctl0 if prev is None else 0.0))
        for e, (w, d, p) in enumerate(races):            # race-morning TSB
            tsb = np.zeros(n)
            const = 0.0
            for off, a, y0 in ((C, ac, ctl0), (A, aa, atl0)):
                sign = 1 if off == C else -1
                ad = a ** d
                if w:
                    tsb[off + w - 1] += sign * ad
                else:
                    const += sign * ad * y0
                tsb[X + w] += sign * (1 - ad) / days[w]
            lo, hi = TSB_A if p == "A" else (TSB_B, 1e3)
            r_lo, r_hi = -tsb, tsb.copy()                 # tsb + s_lo >= lo ; tsb - s_hi <= hi
            r_lo[T + 2 * e], r_hi[T + 2 * e + 1] = -1, -1
            ub += [r_lo, r_hi]
            bub += [const - lo, hi - const]
        cost = np.zeros(n)
        a_races = [(w, d) for w, d, p in races if p == "A"]
        cost[C + W - 1] -= WEIGHT_END_CTL                   # fitness at the end of the plan ...
        for w, d in a_races:                             # ... and, above all, on A-race mornings
            ad = ac ** d
            cost[X + w] -= WEIGHT_RACE_CTL * (1 - ad) / days[w]
            if w:
                cost[C + w - 1] -= WEIGHT_RACE_CTL * ad
        cost[S:S + W] = PENALTY_RAMP
        cost[T:] = PENALTY_TSB
        bounds = [(0, wk["cap"]) for wk in weeks] + [(None, None)] * (2 * W) + [(0, None)] * (W + 2 * E)
        res = linprog(cost, A_ub=np.array(ub) if ub else None, b_ub=np.array(bub) if ub else None,
                      A_eq=eq, b_eq=beq, bounds=bounds, method="highs")
        if res.status != 0:                               # shouldn't happen (all soft); keep a steady load
            tss = np.minimum([wk["cap"] for wk in weeks], ctl0 * days)
            return {"tss": tss, "ctl": np.full(W, ctl0), "ok": False}
        return {"tss": res.x[X:X + W], "ctl": res.x[C:C + W], "ok": True}
