// Today: one day at a time (#today, #today/2026-11-25): the verdict (its why open) and the session (its steps shown) in
// one card, that morning's numbers; ‹ › (and the arrow keys, a swipe on a phone) step through the days (TodayPage). Sync state and setup
// tasks are in the top bar (status_bar.js).
import {Pref, Segmented} from "../controls.js";
import {Page} from "./page.js";
import {api, S} from "../api.js";
import {$, addDays, esc, fmt, hhmm} from "../util.js";
import {BADGE, delta, hint, ICON, morningsStrip, niceDate, profileSVG, rideIt, markButtons, sessionOn, sessions, signsRow,
  STATUS_LABEL, stepsList, today, tone, TYPE_LABEL} from "../widgets.js";
import {router} from "../main.js";
import {markers} from "../markers.js";
import {syncIcon, morningLabel, wellnessAge} from "../status_bar.js";
import {Trend} from "../trend.js";

const ISO_DAY = /^\d{4}-\d{2}-\d{2}$/;
// Your numbers (as on the Rider page), from the physio model's daily states: key, name, unit, divisor, digits
const NUMBERS = [["lt1", "LT1", "W", 1, 0], ["cp", "CP", "W", 1, 0], ["map", "MAP (5 min)", "W", 1, 0],
  ["p20", "20 min", "W", 1, 0], ["w_prime", "W′", "kJ", 1000, 1]];
const SPANS = [7, 14, 30];       // the changes shown, in days
const NUMBERS_TIP = "Your fitness from the physiology model, fresh, and how it moved over the last 7, 14 and 30 days.\n• LT1: the top of easy riding\n• CP: the most you can hold without tiring quickly; FTP is about 1 hour\n• MAP: about your best 5 minutes\n• 20 min: the most you could hold for 20 minutes, fresh and all-out\n• W′: the work you can do above CP, like a battery\n• Small changes are within the model's noise: look at the 30 days\n• More: the Rider page";
const NO_VERDICT = '<svg viewBox="0 0 24 24"><path d="M9.5 9a2.5 2.5 0 1 1 3.5 2.3c-.6.3-1 .9-1 1.6V14"/><path d="M12 17.5v.01"/></svg>';

// The page is styled with Tailwind utilities (styles/README.md): whole class names here, so the build finds them.
// a verdict's colours: its circle, and its word
const CIRCLE = {green: "bg-good-bg text-good", amber: "bg-warn-bg text-warn", red: "bg-bad-bg text-bad"};
const WORD = {green: "text-good", amber: "text-warn", red: "text-bad"};
const CHANGE = {up: "text-good", down: "text-bad", mid: "text-warn"};   // a number against your usual, or its change
// the card's two columns (the verdict, the session); side by side from lg, the verdict on top below that
const COLUMN = "flex min-w-0 flex-col gap-3 px-5.5 py-5";
const EYEBROW = "m-0 text-xs font-semibold uppercase tracking-wider text-muted";
// a strip of numbers: hairlines between the cells (each cell's right and bottom edge; the strip's border clips the
// outer ones), so any number of cells lines up at any width
const STRIP = "grid overflow-hidden rounded-box border border-line bg-surface";
const CELL = "min-w-0 py-2.5 shadow-[1px_0_0_var(--line),0_1px_0_var(--line)]";

class TodayPage extends Page {
  later = new Pref("today.update_later", "");     // the new version you said "Later" to: hidden until the next one

  // the day shown: #today/YYYY-MM-DD, else today
  day() {
    const a = router.routeArg(), td = today();
    return ISO_DAY.test(a) && this.range() && a >= this.range()[0] && a <= this.range()[1] ? a : td;
  }

  // the days there is something to show: the first day with morning numbers or load .. the last planned session
  range() {
    const td = today();
    if (!td) return null;
    const first = S.series?.date?.[0] || S.pmc?.date?.[0] || td, last = sessions().at(-1)?.date || td;
    return [first < td ? first : td, last > td ? last : td];
  }

  dayHref(ds) { return ds === today() ? "#today" : `#today/${ds}`; }

  step(n) {
    const r = this.range(), d = this.day();
    if (!r) return;
    const to = addDays(d, n);
    if (to >= r[0] && to <= r[1]) location.hash = this.dayHref(to);
  }

  header(d) {
    const td = today(), r = this.range(), off = d === td ? 0 : d < td ? -1 : 1;
    const rel = d === td ? null : d === addDays(td, -1) ? "Yesterday" : d === addDays(td, 1) ? "Tomorrow" : null;
    const title = d === td ? (S.name ? `Hi ${esc(S.name)}` : "Today") : rel || niceDate(d, {weekday: "long"});
    const prev = addDays(d, -1), next = addDays(d, 1);
    const arrow = (to, dir, label) => {
      const ok = r && to >= r[0] && to <= r[1];
      return `<a class="btn btn-sm btn-ghost btn-circle text-2xl leading-none text-ink2 no-underline aria-disabled:pointer-events-none aria-disabled:opacity-30"
        ${ok ? `href="${this.dayHref(to)}"` : 'aria-disabled="true"'} aria-label="${label}" title="${label} (${dir === -1 ? "←" : "→"})">${dir === -1 ? "‹" : "›"}</a>`;
    };
    return `<div class="mb-3.5 flex flex-wrap items-center gap-2">
      ${arrow(prev, -1, "Previous day")}
      <div class="min-w-0"><h1 class="m-0">${title}</h1><p class="sub m-0">${niceDate(d, {weekday: "long", day: "numeric", month: "long"})}</p></div>
      ${arrow(next, 1, "Next day")}
      ${off ? `<a class="${BADGE} ${tone("today")} ml-1 no-underline" href="#today">Back to today</a>` : ""}
    </div>`;
  }

  // no Garmin / intervals.icu and no mornings: the one setup step that keeps today's verdict away gets a line here
  nudge(d) {
    if (d !== today() || wellnessAge() != null || S.garmin_api?.configured || S.intervals_icu?.pull) return "";
    return `<div class="ico mb-3.5 flex flex-wrap items-center gap-3 rounded-box border border-dashed border-line bg-surface px-3.5 py-2.5 text-sm [&>svg]:size-5.5 [&>svg]:text-muted">
      ${syncIcon("off")}<span class="min-w-0 flex-[1_1_260px]"><b>Connect Garmin or intervals.icu</b> to get a readiness verdict: your sleep, HRV and resting HR
      each morning. The API key goes in once.</span><a class="btn btn-sm btn-primary" href="#settings/keys/garmin">Garmin</a><a class="btn btn-sm" href="#settings/keys/icu">intervals.icu</a></div>`;
  }

  feel() {
    const ov = S.plan?.override || "";
    return `<div class="flex flex-wrap items-center gap-2.5 text-sm text-muted"><span>How do you feel?</span><div class="join" id="feel">
      <button data-v="" class="btn btn-sm join-item${ov === "" ? " btn-active" : ""}">Normal</button>
      <button data-v="off" class="btn btn-sm join-item${ov === "off" ? " btn-active" : ""}">A bit off</button>
      <button data-v="sick" class="btn btn-sm join-item${ov === "sick" ? " btn-active" : ""}">Sick</button></div></div>`;
  }

  // why a slump (planning.readiness.SlumpCause): what the plan takes it for, and your say in it
  slump(d) {
    const s = S.plan?.readiness?.slump;
    if (d !== today() || !s?.cause || !(s.on || s.lifted)) return "";
    const less = s.cause === "riding_less", said = s.answer || "";
    const hours = s.usual_hours ? ` You rode ${fmt(s.recent_hours, 1)} h a week lately, ${fmt(s.usual_hours, 1)} h before.` : "";
    const head = s.ask ? "Why have you been riding less?" : less ? "Your slump looks like riding too little" : "Your slump looks like being worn out";
    const does = less ? "The plan builds your hours back, mostly easy, with one tempo session a week."
      : s.on ? "The plan keeps you easy until your body is back." : "The plan starts again gently.";
    const b = (v, name) => `<button data-v="${v}" class="btn btn-sm join-item${said === v ? " btn-active" : ""}">${name}</button>`;
    return `<div class="card mb-4 text-sm" id="slumpcard"><b>${head}</b>${hint("Fitness slides either way, but the answers are opposite.\n• Worn out: rest first\n• Riding too little: more time on the bike\n• Your answer decides, for 4 weeks\n• Not sure: the app reads your hours, form, HRV, resting HR and all-out efforts")}
      <p class="my-1.5 text-muted">${s.ask ? "Your hours are down and you're fresh, but your HRV or resting HR is a little off, so it could be either." : ""}${hours} ${does}</p>
      <div class="join" id="slumpwhy">${b("flat", "I felt flat")}${b("busy", "I was busy")}${b("", "Not sure")}</div></div>`;
  }

  // the verdict column: its badge and word in the verdict's colours (st: green / amber / red; none: grey), what it is
  // based on, a line of why, then the rest
  verdictColumn(st, icon, word, basis, why, rest = "") {
    return `<div class="${COLUMN} border-b border-line lg:border-r lg:border-b-0">
      <div class="flex items-center gap-3"><span class="ico grid size-13 flex-none place-items-center rounded-full ${CIRCLE[st] || "bg-surface2 text-muted"} [&>svg]:size-7 [&>svg]:stroke-[2.6]">${icon}</span>
        <div><h2 class="m-0 text-2xl tracking-tight ${WORD[st] || ""}">${word}</h2><div class="text-xs text-muted">${basis}</div></div></div>
      <p class="m-0 text-base">${why}</p>${rest}</div>`;
  }

  noVerdict(title, basis, why, feel = "") {
    return this.verdictColumn("none", NO_VERDICT, title, basis, why, feel);
  }

  verdict(d) {
    const td = today(), rd = S.plan?.readiness || {};
    if (d > td) return this.noVerdict("Not yet", "The verdict comes from that morning", "goodpush judges each day from that morning's sleep, HRV and resting HR, and adjusts the session if it needs to.");
    if (d < td) {
      const m = (rd.mornings || []).find((x) => x.date === d);
      if (!m) return this.noVerdict("No verdict kept", "goodpush keeps the last 7 mornings' verdicts", "That morning's numbers are below, when there are any.");
      return this.verdictColumn(m.status, ICON[m.status] || "", esc(STATUS_LABEL[m.status] || m.status), "That morning's verdict",
        m.reasons.length ? m.reasons.map(esc).join("; ") : "Nothing flagged in sleep, HRV, resting HR or load.");
    }
    const age = wellnessAge();
    if (age == null) return this.noVerdict("No verdict yet", "Readiness needs your mornings",
      "goodpush judges readiness from your sleep, HRV and resting HR. The first verdict comes with your first morning from Garmin.", this.feel());
    const st = rd.status || "green", reasons = rd.reasons || [];
    const basis = age === 0 ? "From this morning's sleep and HRV" : `From ${morningLabel(S.today.wellness_date)}'s data · this morning isn't in yet`;
    const more = `${signsRow(rd)}${morningsStrip(rd)}
      ${reasons.length > 1 || rd.notes?.length ? `<ul class="reasons">${reasons.slice(1).map((r) => `<li>${esc(r)}</li>`).join("")}${(rd.notes || []).map((r) => `<li class="text-muted">${esc(r)}</li>`).join("")}</ul>` : ""}
      ${markers.illWatchLine()}${markers.alphaLine()}`;
    return this.verdictColumn(st, ICON[st] || "", esc(STATUS_LABEL[st] || st), basis,
      esc(reasons[0] || "Nothing flagged in sleep, HRV, resting HR or load."),
      `${this.feel()}<details id="todaywhy" open><summary class="text-sm font-semibold">Why</summary>
      <div class="flex flex-col gap-1.5 pt-1.5 text-sm *:mt-0!">${more}</div></details>`);
  }

  // the session column (its children's own margins off: the column's gap spaces them)
  sessionColumn(label, body) {
    return `<div class="${COLUMN} *:my-0!"><div class="${EYEBROW}">${label}</div>${body}</div>`;
  }

  session(d) {
    const td = today(), pl = S.plan || {};
    const proposal = d === td && pl.proposal?.length ? `<div class="flex flex-wrap items-center gap-2 rounded-field bg-surface2 px-2.5 py-2 text-sm">
      <b>Plan update proposed</b><span class="text-muted">${pl.proposal.length} change${pl.proposal.length > 1 ? "s" : ""} from how your recent sessions went</span>
      <a class="ml-auto" href="#calendar">Review</a></div>` : "";
    const label = d === td ? "Today's session" : d < td ? "What you rode" : "Planned";
    const s = sessionOn(d);
    if (d < td && !s) return this.sessionColumn(label, this.ridden(d));
    if (!s) {
      const body = sessions().length ? `<h3 class="m-0 text-xl">Rest day</h3><p class="why">Nothing planned.</p>`
        : `<h3 class="m-0 text-xl">No plan yet</h3><p class="why">The plan fills in once goodpush has rides to learn from${S.rides?.length ? "" : ": connect Garmin or import your history"}. Or run <code>goodpush plan</code>.</p>`;
      return this.sessionColumn(label, body + proposal);
    }
    if (s.type === "rest") return this.sessionColumn(label, `<h3 class="m-0 text-xl">Rest day</h3>
      <p class="why">${esc(s.why)}</p>${s.adjusted ? `<div class="adj">${esc(s.adjusted)}</div>` : ""}${proposal}`);
    const steps = stepsList(s);
    return this.sessionColumn(label, `<h3 class="m-0 text-xl">${esc(s.title)}</h3>
      <div class="meta">${TYPE_LABEL[s.type] || s.type} · ${hhmm(s.minutes)} · ${fmt(s.tss)} TSS · FTP ${fmt(pl.ftp)} W</div>
      ${profileSVG(s)}
      ${s.adjusted ? `<div class="adj">⚠ ${esc(s.adjusted)}</div>` : ""}
      ${d === td ? markButtons(s) : ""}
      <div class="flex flex-col gap-1.5 text-sm *:mt-0!" id="todaysteps">${steps}
        ${s.note ? `<p class="why">${esc(s.note)}</p>` : ""}<p class="why">${esc(s.why)}</p>
        ${d !== td ? markButtons(s) : ""}</div>
      ${proposal}`);
  }

  // a past day: its rides (the load table), linked to the ride page when it's among the recent rides
  ridden(d) {
    const P = S.pmc || {}, i = (P.date || []).indexOf(d);
    const rides = (S.rides || []).filter((r) => r.date === d);
    if (rides.length) return rides.map((r) => `<h3 class="m-0 text-xl"><a class="text-inherit" href="#ride/${encodeURIComponent(r.id)}">${esc(r.name || "Ride")}</a></h3>
      <div class="meta">${hhmm(r.min)} · ${fmt(r.tss)} TSS${r.np ? ` · NP ${fmt(r.np)} W` : ""}</div>`).join("");
    if (i >= 0 && P.tss?.[i] > 0) return `<h3 class="m-0 text-xl">${esc(P.title?.[i] || "Ride")}</h3><div class="meta">${hhmm((P.hours?.[i] || 0) * 60)} · ${fmt(P.tss[i])} TSS</div>`;
    return `<h3 class="m-0 text-xl">No ride</h3><p class="why">Nothing recorded that day.</p>`;
  }

  // one number in a strip: its name, the value and unit, a line under it (sub, coloured by cls: up / down / mid, or
  // the up / down spans delta() writes), and anything after
  cell(k, v, u, sub, cls = "", after = "", pad = "px-3.5") {
    return `<div class="${CELL} ${pad}"><div class="text-xs text-ink2">${k}</div>
      <div class="text-xl font-semibold tabular-nums">${v}${u ? `<small class="text-xs font-medium text-ink2"> ${u}</small>` : ""}</div>
      <div class="text-xs [&_.down]:text-bad [&_.up]:text-good ${CHANGE[cls] || "text-muted"}">${sub || "&nbsp;"}</div>${after}</div>`;
  }

  // that morning's numbers: today's from S.today (with your usual), another day's from the daily series
  strip(d) {
    const td = today();
    let t = null;
    if (d === td) t = wellnessAge() === 0 ? S.today : null;
    else if (d < td) {
      const D = S.series || {}, i = (D.date || []).indexOf(d);
      if (i >= 0) t = Object.fromEntries(Object.keys(D).map((k) => [k, D[k][i]]));
    }
    if (!t || [t.sleep_h, t.hrv, t.rhr].every((v) => v == null)) return "";
    const hrvRange = t.hrv_base_low && t.hrv_base_high ? `range ${fmt(t.hrv_base_low)}–${fmt(t.hrv_base_high)}` : "";
    const hrvCls = t.hrv == null || !t.hrv_base_low ? "" : t.hrv < t.hrv_base_low ? "down" : t.hrv > t.hrv_base_high ? "mid" : "up";
    return `<div><h2 class="${EYEBROW} mb-1.5">${d === td ? "This morning" : "That morning"}</h2><div class="${STRIP} mb-4 grid-cols-3 lg:grid-cols-6">
      ${this.cell("Sleep", hhmm(t.sleep_h * 60, false), "h", delta(t.sleep_h, t.sleep_h_base, " h", true, 1))}
      ${this.cell("Sleep score", fmt(t.sleep_score), "", t.sleep_score_base ? `usual ${fmt(t.sleep_score_base)}` : "")}
      ${this.cell("HRV", fmt(t.hrv), "ms", hrvRange, hrvCls)}
      ${this.cell("Resting HR", fmt(t.rhr), "bpm", delta(t.rhr, t.rhr_base, " bpm", false))}
      ${this.cell("Body battery", fmt(t.body_battery_max), "", "overnight high")}
      ${this.cell("Form (TSB)", (t.tsb > 0 ? "+" : "") + fmt(t.tsb), "", `load ${fmt(t.ctl)} · fatigue ${fmt(t.atl)}`)}
    </div></div>`;
  }

  // the physio model's LT1, CP · FTP, MAP, 20 min and W′ on day d, each with its change over SPANS (not ahead of
  // the model's last day: those are the plan's forecast)
  numbers(d) {
    const T = new Trend(S.physio);
    if (!S.physio || T.index(d) < 0) return "";
    const cells = NUMBERS.map(([k, name, unit, div, nd]) => {
      const v = T.value(k, d);
      if (v == null) return "";
      const ftp = k === "cp" && T.value("ftp", d) != null ? `FTP ${fmt(T.value("ftp", d))} W` : "";
      const chg = SPANS.map((n) => {
        const c = T.change(k, d, n), [w, cls] = Trend.words(c == null ? null : c / div, nd);
        return `<dt class="row-start-1 whitespace-nowrap text-2xs text-muted">${n} d</dt><dd class="row-start-2 m-0 text-sm font-semibold ${CHANGE[cls] || "text-ink2"}">${w}</dd>`;
      }).join("");
      return this.cell(k === "cp" ? "CP · FTP" : name, fmt(v / div, nd), unit, ftp, "",
        `<dl class="mt-1.5 mb-0 grid grid-cols-[repeat(3,auto)] justify-start gap-x-2 tabular-nums lg:gap-x-3" aria-label="${name}: change over ${SPANS.join(", ")} days">${chg}</dl>`,
        "px-2.5 lg:px-3.5");
    }).join("");
    if (!cells) return "";
    return `<div id="todaynumbers"><h2 class="${EYEBROW} mb-1.5 flex items-center gap-1.5">${d === today() ? "Your numbers" : "Your numbers that day"}${hint(NUMBERS_TIP)}
      <a class="ml-auto text-xs font-medium normal-case tracking-normal" href="#rider">More →</a></h2><div class="${STRIP} grid-cols-3 lg:grid-cols-5">${cells}</div></div>`;
  }

  html() {
    const td = today();
    if (!td) return `<h1>${S.name ? `Hi ${esc(S.name)}` : "Today"}</h1>${this.updateLine()}${this.nudge(td)}<div class="card text-muted">No data yet. Connect Garmin
      or intervals.icu (the sync icon at the top: two arrows) or drop your Garmin or Strava export (.zip) anywhere on this page.</div>`;
    const d = this.day();
    return `${this.header(d)}
      ${this.updateLine()}
      ${this.nudge(d)}
      <div class="mb-4.5 grid grid-cols-1 overflow-hidden rounded-box border border-line bg-surface lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">${this.verdict(d)}${this.session(d)}</div>
      ${this.strip(d)}
      ${this.testLine(d)}
      ${this.slump(d)}
      ${this.numbers(d)}`;
  }

  // a newer GoodPush is out (app.updates.UpdateCheck): where to get it, until you install it or say Later to it
  updateLine() {
    const u = S.update || {};
    if (!u.newer || this.later.value === u.latest) return "";
    return `<div class="card mb-3.5 flex flex-wrap items-center gap-3 text-sm" id="update"><span class="min-w-0 flex-[1_1_260px]"><b>GoodPush ${esc(u.latest)} is out</b>
      <span class="text-muted">(you have ${esc(u.current)}). Install it over this one: your data stays.</span></span>
      <a class="btn btn-sm btn-primary" href="${esc(u.url)}" target="_blank" rel="noopener">Download</a><button class="btn btn-sm btn-ghost" id="updatelater" type="button">Later</button></div>`;
  }

  // a test ridden on day d or the day before: what it told the model (models.physio.TestGain), linking to the ride
  testLine(d) {
    const g = (S.test_gains || []).filter((x) => x.date === d || x.date === addDays(d, -1)).at(-1);
    if (!g) return "";
    const when = g.date === d ? (d === today() ? "Today's test" : "That day's test") : (d === today() ? "Yesterday's test" : "The test the day before");
    return `<div class="card text-sm mb-4"><a href="#ride/${encodeURIComponent(g.id)}">${when}</a>${g.name ? ` <span class="text-muted">(${esc(g.name)})</span>` : ""}: ${esc(g.why || "")}</div>`;
  }

  wire() {
    $("#updatelater")?.addEventListener("click", () => { this.later.set(S.update.latest); $("#update").remove(); });
    document.querySelectorAll("[data-ride-key]").forEach((b) => b.addEventListener("click", () => rideIt(b.dataset.rideKey)));
    if ($("#slumpwhy")) new Segmented("#slumpwhy", (b) => api.action({action: "slump_answer", value: b.dataset.v}, "Updating your plan…"));
    if ($("#feel")) new Segmented("#feel", (b) => api.action({action: "override", value: b.dataset.v}, "Adjusting today's plan…"));
  }
}
export const todayPage = new TodayPage();

// ← / → step through the days; on a phone, a sideways swipe on the page (DaySteps: listening from the start)
class DaySteps {
  touch = null;                  // where a one-finger touch on the page began

  listen() {
    document.addEventListener("keydown", (e) => this.key(e));
    document.addEventListener("touchstart", (e) => this.start(e), {passive: true});
    document.addEventListener("touchend", (e) => this.end(e), {passive: true});
  }

  key(e) {
    if (router.route() !== "today" || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
    if (e.target.closest?.("input, textarea, select, [contenteditable], .join, .stpop")) return;
    if (e.key === "ArrowLeft") { e.preventDefault(); todayPage.step(-1); }
    if (e.key === "ArrowRight") { e.preventDefault(); todayPage.step(1); }
  }

  start(e) {
    this.touch = router.route() === "today" && e.touches.length === 1 && e.target.closest("#main")
      && !e.target.closest("svg, .join, details") ? {x: e.touches[0].clientX, y: e.touches[0].clientY} : null;
  }

  end(e) {
    if (!this.touch) return;
    const dx = e.changedTouches[0].clientX - this.touch.x, dy = e.changedTouches[0].clientY - this.touch.y;
    this.touch = null;
    if (Math.abs(dx) > 70 && Math.abs(dy) < Math.abs(dx) / 2) todayPage.step(dx < 0 ? 1 : -1);
  }
}
new DaySteps().listen();
