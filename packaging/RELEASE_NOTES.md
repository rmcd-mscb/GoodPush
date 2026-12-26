## goodpush 0.16.0

Analyse your cycling training and plan the next weeks, on your own computer, from your Strava / Garmin exports,
the Garmin Personal API or intervals.icu.

### New in 0.16.0

- **A slump: worn out, or riding too little?** Fitness slides either way, but the answers are opposite, so the plan
  now tells them apart:
  - Worn out: easy riding, then a gentle restart, as before. Your hours no longer sink with every low week.
  - Riding too little: your hours build back towards your usual, mostly easy, with one tempo session a week.

  Today says which one it looks like. **I felt flat** or **I was busy** decides it for 4 weeks.
- **Plateaus.** When your fitness stops rising at a steady load, the plan puts in a recovery week, then a block with a
  different kind of hard session.
- **An earlier warning.** Signs just short of a slump hold your weekly hours where they are for a week.
- **How your all-out effort went.** After an FTP test, a ramp test or an all-out step from your plan, the ride's page
  compares your power with what the model expected that day, and your peak heart rate with your max and your
  earlier efforts. One effort is a hint, not a diagnosis.
- **All-out steps you stop early still count**, at the length you rode. Easy riding after a short all-out step no longer
  passes for a longer all-out effort.
- **Power over time** on Rider: 12 durations, from 5 seconds to 2 hours. The scale fits the ones you pick.
- **Your morning numbers and the days before.** What your HRV and resting heart rate should be after hard riding now
  looks at each of the last 7 days, not only yesterday, and only where that predicts them better.
- **Riding in resistance or sim mode** shows the step's target watts and colours your power against it, as in ERG.
  Resistance now starts at 10 % (was 30 %).
- **Fixes:**
  - Over-unders and other formats you made easier or harder no longer stay in a slump's easy weeks.
  - A session you rode on one computer stays as you rode it when the other one had planned that day again.
  - Mac and Linux: background model runs start in a safer way, which could have frozen them.


### New in 0.15.0

- **Each week says what it trains.** The Plan page's weeks show a focus line, e.g. "VO2max (your aerobic
  ceiling) + Threshold (power near FTP)", the most frequent hard session first; easy weeks say recovery, taper or
  endurance. The Calendar shows it on each week's total (hover for the words), and plan.md has a Focus column.
- **Track races.** Track is a race type: race days plan like a crit, and the model aims your form at 1, 4 and
  20-minute efforts.
- **The model always sizes your weeks.** The Weekly load setting is gone: the physiological model picks each
  week's riding. Until it has a fit, the fixed fitness-ramp rules still do (the CTL ramp settings now say so).
- **Polarized, said plainly.** Hard days above LT2 (VO2max, anaerobic), almost nothing between LT1 and LT2: no
  tempo, sweet spot or steady threshold. Want threshold work? That's Pyramidal.
- **Clearer settings.** Model: draws says what it does and that it only matters with Hard days = Model; Ramp test
  every 0 = never ask for a ramp test.


### New in 0.14.0

- **Pmax stays within what you've ridden.** The physiological model (now v19) could put your sprint power far above
  anything you'd ever done, and that lifted CP and MAP with it. Now:
  - your best 5 s of each 8 weeks, when it's near your best of the year, holds the short end of your power curve;
  - Pmax is capped at your best 1 s ever, and your 5 s, 1, 5 and 20 min power at 10 % over your best ever (you're
    rarely fresh for a best).

  On test riders with a known physiology, Pmax went from 10-28 % too high to within 1 %, and CP from 7-8 % too
  high to 2-3 %. Without a recent sprint, Pmax shows as "an upper estimate" on the Model page.
- **Setup guide: Ride your plan.** A fourth stage: look over your plan, send it to a ride app, ride your first
  session and read it afterwards.
- **Help > Riding a session indoors / outdoors**: step by step, with the ride window on a smart trainer, another
  app, or your bike computer on the road.

After updating, your model refits once (the new version); run its full fit again for fresh ranges.


### New in 0.13.0

- **A setup guide, step by step.** The Setup checklist in the top bar now walks you through three stages: connect
  your data, check it, plan your season. Checking takes you to each page with a bar at the bottom saying what to
  look at:
  - Is everything coming in? Every light on the Sync page green.
  - Spikes and bad readings: rides whose power was set aside, to keep or reject.
  - Does your power curve look like you?
  - Your weight and heart rates, then the full model run.
  - Your races, your week (hours, rest days, key days, days away) and a ride app.

  **Looks right** ticks a task and moves on to the next.
- **Rides with power set aside**: Rides can show only those (the tick box beside the search).
- **Help > Reading a ride and a session**: what to look at after a ride (load, intervals, heart-rate drift, new
  bests) and in a planned session before you ride it (its steps, why it's there, why it changed, easier / harder).
- **Click the power-duration curve** on Rider to open the ride a best came from, and check it or mark its power
  wrong.

### New in 0.12.0

- **When you're in a slump, the plan backs off.** A decline over weeks (HRV or resting HR off your level for a
  week, short sleep or late bedtimes, or fitness sliding: two of these together) makes the plan:
  - a recovery week from that morning: easy riding only, each day kept light;
  - no tests or all-out efforts until a week after the slump lifts;
  - then two weeks easing back in: one session a week, tempo only (no VO2max yet), a step below your level.

  It lifts on the trend, not on one good morning. Today says why, and notes short sleep with the bedtime of
  your nights of 7 hours or more. Settings > Diagnostics shows whether a slump is on.
- **The classic power-duration curve** on Rider: your all-time and last-180-day bests from 5 s to 2 h, with the
  model's curve, fresh and with today's fatigue.
- **Share a cleaned copy of your data** (Settings > Backup and sharing > Share), for someone looking into a problem
  with your numbers: one .zip in Downloads, with ride names, notes, gear, your name, ride ids, where you live and
  your sign-ins taken out.
- **Races:**
  - **Repeating races**: every 1, 2 or 4 weeks up to a last date, as one series. Deleting one can delete them all.
  - **Copy as text** on Plan > Races: the list one race per line, which pastes back the same, series included.
- **Your name from the top bar**: the pen next to it changes the name the app shows, without re-analysing.
- **Start over** (Settings > Data): everything worked out from your data is deleted and rebuilt from your
  downloads and ride files. Your settings and sign-ins stay; a box also clears the plan and races.
- **Removing an athlete can delete their folder too**, after a second question.
- **New workspaces size their weeks with the physiological model** (`load_model = "physio"`). Without a model fit
  yet, the plan uses the training-load rules as before.
- **Settings asks less**: no Sex field and no Life events card. Days away stay on the Calendar; illnesses are
  recorded with Today's **Sick** button or in a ride note.

### New in 0.11.0

- **Rides, sleep and HRV on your own clock, which follows travel.** Each ride keeps the time zone it was ridden
  in, so rides no longer move a day when your time zone setting is off or you travel. Away from home, Today and
  the plan follow the zone of your last ride for up to 14 days. Ride files and Garmin health files are read again
  once after updating.

### New in 0.10.0

- **Bring in from: Garmin, intervals.icu or both.** With both keys set, choose where rides, sleep and HRV come
  from: for example keep intervals.icu only for sending the plan, or take everything from intervals.icu. The
  choice is in the sync menu, the Sync page and Settings > API keys.
- **Fixed on macOS:** downloads from intervals.icu, Strava, Google Health, Garmin's Personal API and the update check
  failed with "certificate verify failed". The app now uses your computer's own certificates.

### New in 0.9.0

- **The app tells you when a new GoodPush is out.** Once a day it asks GitHub for the latest version number (nothing
  of yours is sent); when a newer one is out, a line at the top of Today says so, with **Download** and **Later**.
  Turn it off in **Settings > Updates**.
- **Backups, easier to restore.** A backup dropped on the app now opens **Settings > Backup > Restore** with it
  filled in (before, it was taken for a Garmin export). A backup made by a newer GoodPush asks you to update first,
  and Settings > Diagnostics shows your last backup and where a restored athlete came from.
- **The guide** explains moving to a new computer (Several athletes, several computers).

In GoodPush since 0.7.1, but missing from earlier notes:

- **Moving to a new computer.** **Settings > Backup** puts your rides, health data, plan, model fits and settings in
  one file; with a passphrase, your sign-ins go too, sealed with it. On the new computer, restore it: the two
  computers never need to be on at once (`goodpush backup` / `goodpush restore` from a terminal).
- **Paired computers can share keys.** Under **Settings > Other computers**, a computer can give the others its
  Garmin and intervals.icu keys, so they download by themselves while it's off. Off unless you tick it.

### New in 0.8.0

- **Your data from intervals.icu instead of Garmin.** For riders whose watch and apps send everything to
  intervals.icu (Wahoo, Coros, Zwift, Oura, ...): the setup's first step is now **Connect your data**, Garmin or
  intervals.icu. With intervals.icu, its API key brings in your whole history (every ride with its original file,
  and each morning's sleep, HRV, resting HR and weight), then checks daily for what's new. Rides intervals.icu got
  from Strava can't be passed on: drop your Strava export into the app for those. With Garmin connected too,
  Garmin's copy wins; intervals.icu fills the gaps, and HRV is never mixed between devices. Already sending your
  plan to intervals.icu? Nothing changes unless you tick *Also bring in my rides, sleep and HRV* under its key.
- **Automatic checks that work daily.** "Check by itself every N hours" now counts from your last update, not from
  when the app started, so a daily check also happens when you open the app every morning (not in its first 10
  minutes). Set it for intervals.icu under **Settings > intervals.icu**; the same setting checks Garmin.
- **The long ride on the weekend.** With hours per day, the long ride goes on your longest day; when several days
  have as many hours it now goes on your long ride day (Saturday by default), then the weekend, instead of the first
  of them (equal hours every day put it on Monday).
- **After a test, what it told the model.** The ride's page and Today show what your test moved: the model fitted
  with and without the test, and whether your best powers looked all-out.
- **A planned session over your ride counts riding seconds**, like the workout timer: it waits through stops.
- **Beats lost on the radio** while riding with GoodPush are recorded as such and split exactly for alpha1, and a
  strap losing contact on and off no longer fails a ride's alpha1 (alpha1 is worked out again for your rides).
- **The app's look**: every page on Tailwind CSS and daisyUI's components, the top bar a navbar with the phone's
  dock (thanks, Vincent).

### New in 0.7.1

- **Retired: the old gain and decline periods.** "Your builds compared", the **Progress gain** setting, the
  dashboard's and profile's gains / declines tables and the ramp-band tables are gone: the climbs, holds and falls
  of your load replace them.
- **Guide:** a new page, "Climbs, holds and falls", explains how the load line is read, the three reviews, the
  pattern tests and how your ramp range is set. The methods, app and plan pages no longer mention push weeks or
  builds compared.
- The old overreaching markers file is removed when the illness markers are learned again.

### New in 0.7.0

- **Illness markers learn only from illnesses you recorded:** sickness in your ride notes, illness events and days
  you marked Sick on Today. A training break's guessed cause no longer teaches them: that guess is built from the
  same signals (resting HR, HRV) the markers are tested on. They're learned again once after updating.
- **No overreaching watch:** with only a handful of fair cases it couldn't be learned reliably. Overreaching still
  counts where it can be judged: a fall in your load with illness or overreaching inside sets the top of your
  ramp range. Today's morning check (sleep, HRV, resting HR) is the day-to-day guard.
- **Retired: labelling breaks and marking periods.** "What was it?" on training breaks and **Mark periods** on the
  load chart are gone; causes come from what the app knows (sick days, days away, recovery phases) and your
  body's readings. Clicking a break on the load chart shows its numbers.
- **Fitness page:**
  - Training breaks are shaded only with **Trend** on, together with the climbs, holds and falls.
  - The load (CTL) line is drawn in front of fatigue (ATL).
  - **All data:** sleep, sleep score, HRV and resting HR show each day faintly with a line smoothed over about a
    week; hours on the bike and TSS are weekly totals (Monday to Sunday; the week so far dashed, with its total in
    the hover). The charts are shorter so more fit on screen, and their scales no longer go below 0 (or above 100
    for the sleep score).

### New in 0.6.1

- **Fixed:** 0.6.0 didn't load in the browser (a broken line in the Fitness page's code). Please update.
- **A paired computer's address** (Settings > Computers > **Address**): when its IP changed, or to use a name that
  doesn't change (like `name.local`), without pairing again.

### New in 0.6.0

- **Your load's climbs, holds and falls.** The Fitness page's **Trend** button shades where your training load (CTL)
  climbed (green), held near its top (amber) and fell (red), found at every time scale at once so small wobbles
  don't count. Click a band for its numbers; click near the line for that day's ride.
- **Your climbs: what each brought.** Every climb with its pace, steepest 4 weeks, how it ended (a sharp last week),
  its mix of riding, your HRV and resting heart rate through it, and the fitness it brought (the model's CP per
  point of load, and your best 5 / 20-minute power after it).
- **Your falls: what each cost.** The days off in it and why (illness, travel, ... from what the app knows and your
  body's readings), the fitness lost and how long until your load was back.
- **Your holds: did fitness keep coming?** While your load holds, fitness should keep rising as the climb's gains
  land; if it slides instead, the hold is marked as a stall, also the one you're in now.
- **Findings, tested:** each table says which patterns in your own history are unlikely to be chance (with your
  history as the only data, they're hypotheses), or that there's no clear pattern yet.
- **Your ramp range from your climbs:** the slowest build that brought gains and, when your falls show it, the
  build that ran into illness or overreaching. The plan's "slow" / "fast" weeks and, with the ramp settings at 0,
  its ramps use them.
- **No push weeks:** a block's last loading week before the recovery week no longer overloads; every week stays
  within your ramp.
- **Retired:** the dashboard's "overload blocks" (fixed acute:chronic and ramp thresholds) and the Biggest gains
  fold; break labels no longer decide a break's cause.
- **Fixed:** the charts under the Fitness chart no longer show their hover box through it while you scroll.
- **Zone colours** run from navy (easy) to yellow (hard) in both themes.

### New in 0.5.0

- **Physiological model v18: slow change over the years is kept apart from training.** Your level without training
  (age, health, life) may now drift slowly, about a step a quarter. Before, a fitness that fell or rose over years
  for reasons other than training made the model think training did little, and "% from training" dropped. On the
  Model page the tile now gives the share of your ups and downs that training explains apart from that slow change,
  and how large the slow change is. Forecasts and the plan keep your level where it is today.
- On the first run after updating, your fit is redone (about a minute); the ranges need a new full run (the Model
  page shows the command).
- **The heart-rate split on a first fit:** a new model's first fit now splits your rides' heart rate by its evidence
  straight away, instead of using power alone until older data changed.
- **Model starts on** (Settings > Physiological model): the first day the model learns from. Leave it empty for your first
  ride with power. A change refits the model.
- **Fixed:** Garmin export rides from Zwift events (whose file is created before the ride starts) now get their
  ride file.

### New in 0.4.1

- **Today, one card for the day:** this morning's verdict with its reasons, how you feel, and today's session with
  its steps. **‹ ›** beside the date (or the arrow keys, or a swipe on a phone) steps through the days: what you rode
  and that morning's numbers, or what's planned.
- **The last 7 mornings** are a row of ovals; hover one for the day and why.
- **Setup n/4** at the top right lists what's left to set up: Garmin, your whole history, the model's full run, a
  ride app.
- **Sync icon (two arrows)** at the top right: whether your data is up to date, **Update now**, and the new Sync page
  with the last update's log. Everything still stays on your computer.
- **Colour-blind-safe colours:** every red / amber / green (verdicts, status chips, the morning ovals, the sync
  state) is now a teal green, amber and crimson that stay apart for red-green and blue-yellow colour blindness.
- **The physiology model's lines** (LT1, CP, MAP, ...) and their legends take the colour of the training zone each
  one falls in.
- **The app's own dialogs** instead of the browser's OK / Cancel boxes, with buttons that say what they do.
- **Fixed:** "Unable to decompress Zstandard data" when the installed app and a copy run from source shared a
  workspace.

### New in 0.4.0

- **A broken power meter no longer throws off your fitness.** One ride with power no rider could hold (say minutes
  at 1000 W at an easy heart rate) used to lift the whole fitted history. Now:
  - the model treats a best power far above your curve as a probable bad reading and sets it aside (the Rider page
    says so when you hover it);
  - a ride whose minutes are far above your usual while your heart rate stayed easy loses its best powers. Its
    time and load still count;
  - you can mark power as wrong yourself: **Power is wrong** on the Ride page, or rides, days and date ranges in
    Settings > Importing (a meter that read high for weeks). Those rides count as rides without power. Power that
    was flagged but is real can be kept with one click;
  - the model's starting point is the median of your first year's 8-week bests, so one glitch can't move it.
- **Physiological model v17.** On the first run after updating, your fit is redone from your rides, about a minute.
  It never builds on the old version's fit, so a fit that had gone wrong doesn't carry over. The ranges need a new
  full run (the Model page shows the command).
- **A new look:** light and dark themes with readable colours, one style for buttons and fields, and a bottom bar on
  phones that reaches every page.
- **Settings in sections** you can open and close, and **Fit the model from scratch** under Data and model.
- Python 3.12 or later is needed to run from source.

### What goodpush does

- **Fitness:** training load, FTP, thresholds (LT1 / LT2 from alpha1), power curve, a physiological model of how
  your fitness changes with training.
- **Plan:** an adaptive plan built around your races, the hours you have and how you're recovering; interval
  progression; sessions in your own watts; Incyclist and .zwo / .fit workouts.
- **Calendar:** drag sessions to any day, copy / paste them, drop a ride on a session to link it (or unlink it).
- **Rides:** power, heart rate and alpha1 in riding time (stops left out), intervals in zone colours, the planned
  session's targets lined up with what you rode.
- **Recovery:** sleep, HRV and resting heart rate; readiness that flags short nights and late bedtimes.
- **Ride on the trainer** (ANT+): ERG workouts with a small on-top overlay, recorded as .fit files.

## Download

| Your computer | File |
|---|---|
| Mac with Apple Silicon (M1 or later) | `goodpush-mac-apple-silicon.dmg` |
| Mac with an Intel processor | `goodpush-mac-intel.dmg` |
| Windows 10 / 11 | `goodpush-windows-setup.exe` |
| Linux (64-bit) | `goodpush-linux.tar.gz` |

Not sure which Mac you have? Apple menu > About This Mac: "Chip: Apple M…" is Apple Silicon, "Processor: Intel" is Intel.

## Why your computer warns you, and how to open it anyway

goodpush is free and isn't **code-signed**. Signing means paying Apple and Microsoft every year to vouch for the
developer; without it, your computer can't check who made the app, so it warns you the first time. The warning is
about the missing signature, not about anything goodpush does. It runs only on your computer and your data never
leaves it.

- **Mac:** open the .dmg and drag goodpush to Applications. Open it: macOS says it can't be verified, click **Done**.
  Then go to **System Settings > Privacy & Security**, scroll down to "goodpush was blocked" and click **Open Anyway**.
  Only the first time.
- **Windows:** run the setup. If "Windows protected your PC" appears, click **More info**, then **Run anyway**.
- **Linux:** unpack it (`tar -xzf goodpush-linux.tar.gz`), then `sh goodpush/install.sh`.

goodpush opens in your web browser, with an icon in the menu bar (Mac) or system tray (Windows) to open it again or quit.

## Licences

goodpush is free software under the GNU AGPL v3.0 or later, with the attribution terms in `NOTICE`. Each download includes `THIRD_PARTY_NOTICES.txt` for the libraries it bundles. The Windows
installer includes Zadig (GPLv3, unmodified) for the ANT+ USB driver; its source for this exact version is the
`libwdi-…-source.tar.gz` file below.
