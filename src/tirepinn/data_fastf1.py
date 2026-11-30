"""Loading real F1 telemetry and building the model's variables.

The central problem with real data is that **nothing the model needs is
directly observable**: the tire's internal temperature, the vertical load and
the state of the tread are proprietary to each team. All that is public is
onboard telemetry (speed, throttle, brake, gear, GPS position) and lap times.

This module bridges that gap with proxy variables derived from telemetry:

    q_fric  specific frictional energy per lap, integrating total acceleration
            times speed. This is the heat-generation term of (E1).
    load    mean mechanical load in g, combining lateral and longitudinal
            acceleration. This is the Archard term of (E2).
    speed   mean speed, which governs convective cooling.

Lateral acceleration is not in the telemetry: it is reconstructed by
differentiating the GPS trajectory twice, with prior smoothing because a
numerical second derivative amplifies sampling noise.

The degradation observable is pace loss corrected for everything that changes
lap time with race lap but is not the tire: fuel burn plus track evolution. That
combined effect is estimated per race rather than assumed, because it varies
from -0.026 to -0.097 s/lap across circuits and a wrong constant biases each
circuit differently. See `_estimate_race_lap_effect`.
"""

from __future__ import annotations

import hashlib
import logging
import pickle
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import race_library
from .config import COMPOUND_INDEX, DataConfig, PhysicsConfig
from .dataset import Stint, StintDataset, race_codes
from .race_library import RaceLaps

_G = 9.80665


def _require_fastf1():
    try:
        import fastf1
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "FastF1 is not installed. Install the dependencies with "
            "`pip install -r requirements.txt` or use --source synthetic."
        ) from exc
    return fastf1


# --------------------------------------------------------------------------
# Following a long load
# --------------------------------------------------------------------------
class UnknownRace(RuntimeError):
    """The name matches no race of the season, or several."""


class NoDriverLaps(RuntimeError):
    """The chosen drivers have no usable lap in this session (the session is fine)."""


class NotDownloaded(RuntimeError):
    """The race is not on disk and `offline_only` forbids downloading it."""


class LoadCancelled(Exception):
    """Raised by a progress hook to stop a load between two steps.

    Races finished before the stop are already in the race library.
    """


class LoadProgress:
    """Hooks to follow a load race by race; the defaults do nothing.

    `step` reports what happens inside the current race, with the fraction of
    that race done (0-1). Its `key` is one of "library" (read from the
    library), "download" (FastF1 starts), "fastf1" (a FastF1 log line, in
    `detail`), "telemetry" (`k` of `n` drivers done, latest `driver`) and
    "save". A hook
    may raise `LoadCancelled` to stop.
    """

    def race_start(self, gp: str, session: str, index: int, total: int) -> None:
        pass

    def step(self, key: str, fraction: float, **info) -> None:
        pass

    def race_done(self, gp: str, session: str, n_stints: int, origin: str, seconds: float) -> None:
        """`origin`: "library" (nothing downloaded) or "download"."""

    def race_failed(self, gp: str, session: str, error: str) -> None:
        pass

    def race_skipped(self, gp: str, session: str, reason: str) -> None:
        """Not on disk while only downloaded races may be used."""

    def race_duplicate(self, gp: str, session: str, same_as: str) -> None:
        """`gp` names the same event as `same_as`, already in the list: not loaded twice."""


_SILENT = LoadProgress()

# How far into a download each FastF1 message is, roughly by the data volume
# behind it: car telemetry and GPS positions are most of it. The rest of the
# race (0.45-0.95) is processing the telemetry, driver by driver.
_FASTF1_STAGES = (
    # Most specific first: the first marker found in a message wins.
    ("session info", 0.02), ("driver list", 0.03), ("timing app data", 0.10),
    ("Processing timing", 0.12), ("timing data", 0.05), ("track status", 0.14),
    ("session status", 0.15), ("race control", 0.16), ("lap count", 0.17),
    ("Fetching car data", 0.18), ("Parsing car data", 0.30),
    ("Fetching position data", 0.32), ("Parsing position data", 0.42),
    ("weather", 0.44), ("Finished loading", 0.45),
)


class _ForwardFastF1(logging.Handler):
    """Passes FastF1's own progress lines on to a `LoadProgress`."""

    def __init__(self, progress: LoadProgress):
        super().__init__(logging.INFO)
        self.progress = progress
        self.fraction = 0.0

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage().strip()
        for marker, fraction in _FASTF1_STAGES:
            if marker.lower() in message.lower():
                self.fraction = max(self.fraction, fraction)
                break
        self.progress.step("fastf1", self.fraction, detail=message)


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Savitzky-Golay smoothing, falling back to a moving average if scipy fails."""
    n = values.size
    if n < 5:
        return values
    window = min(window if window % 2 else window + 1, n if n % 2 else n - 1)
    if window < 5:
        return values
    try:
        from scipy.signal import savgol_filter

        return savgol_filter(values, window, 2)
    except Exception:  # pragma: no cover
        kernel = np.ones(window) / window
        return np.convolve(values, kernel, mode="same")


def _smoothing_window(t: np.ndarray, seconds: float = 1.0) -> int:
    """Smoothing window in samples, set by time rather than by count.

    FastF1 merges car telemetry (~10 Hz) with GPS position (~4 Hz) by
    interpolating, so the effective sampling rate varies between laps and
    sessions. A window fixed in samples would smooth differently in each case; a
    window fixed in seconds always applies the same physical filter. This
    matters because lateral acceleration comes from a second derivative, and
    linearly interpolated stretches produce artificially large ones.
    """
    dt = float(np.median(np.diff(t)))
    if not np.isfinite(dt) or dt <= 0:
        return 11
    return max(5, round(seconds / dt) | 1)


def _lap_dynamics(tel: pd.DataFrame) -> dict[str, float] | None:
    """Extract the dynamic variables of one lap from its telemetry.

    Returns None if the lap has too few samples to differentiate.
    """
    if tel is None or len(tel) < 20:
        return None

    t = tel["Time"].dt.total_seconds().to_numpy(dtype=float)
    speed = tel["Speed"].to_numpy(dtype=float) / 3.6  # km/h -> m/s
    if not np.all(np.diff(t) > 0):
        # Merged telemetry can repeat a timestamp; derivatives need strictly increasing t.
        keep = np.concatenate([[True], np.diff(t) > 0])
        t, speed, tel = t[keep], speed[keep], tel.loc[keep]
        if t.size < 20:
            return None

    window = _smoothing_window(t)
    speed = _smooth(speed, window)
    a_long = np.gradient(speed, t)
    a_lat = _lateral_acceleration(tel, t, window)

    duration = float(t[-1] - t[0])
    if duration <= 0:
        return None

    a_total = np.sqrt(a_lat**2 + a_long**2)
    # Specific frictional power: |a| * v, averaged over the lap time.
    q_fric = float(np.trapezoid(a_total * speed, t) / duration)
    return {
        "q_fric_raw": q_fric,
        "load_raw": float(np.mean(a_total) / _G),
        "speed_raw": float(np.mean(speed)),
    }


def _lateral_acceleration(tel: pd.DataFrame, t: np.ndarray, window: int) -> np.ndarray:
    """Lateral acceleration [m/s^2] reconstructed from the GPS trajectory.

    FastF1 gives X, Y in decimetres. The magnitude of the velocity-acceleration
    cross product divided by the speed is exactly the normal component of the
    acceleration. Both derivatives are numerical, hence the smoothing before and
    after.
    """
    if not {"X", "Y"}.issubset(tel.columns):  # pragma: no cover - no position data
        return np.zeros_like(t)

    x = _smooth(tel["X"].to_numpy(dtype=float) / 10.0, window)
    y = _smooth(tel["Y"].to_numpy(dtype=float) / 10.0, window)
    dx, dy = np.gradient(x, t), np.gradient(y, t)
    ddx, ddy = np.gradient(dx, t), np.gradient(dy, t)
    planar_speed = np.sqrt(dx**2 + dy**2)
    a_lat = np.where(
        planar_speed > 1.0,
        np.abs(dx * ddy - dy * ddx) / np.maximum(planar_speed, 1e-6),
        0.0,
    )
    return np.clip(_smooth(a_lat, window), 0.0, 6.0 * _G)  # 6 g is an F1 car's ceiling


def _estimate_race_lap_effect(df: pd.DataFrame, n_knots: int = 4) -> np.ndarray:
    """Estimate how lap time changes with race lap, for reasons other than the tire.

    Two effects make a car faster as a race progresses: it burns off ~100 kg of
    fuel, and the circuit rubbers in. **They are not separable from each other** --
    both are smooth monotone functions of race lap -- so estimating them
    individually would invent a decomposition the data cannot support. What is
    estimable, and what this returns, is their sum.

    Estimating it beats assuming it. A fixed s/lap fuel figure cannot know that a
    7 km lap burns more fuel per lap than a 4 km one: measured across 2026, the
    combined effect ranges from -0.026 s/lap at Miami to -0.097 at Spa, against a
    typical assumed -0.055. Over a 20-lap stint that is a bias between -0.57 s
    and +0.83 s, comparable to the entire degradation signal, and with different
    signs at different circuits -- so it does not cancel, it distorts precisely
    the circuit-to-degradation relationship the model is trying to learn.

    Identification comes from cars carrying tires of different ages at the same
    race lap, because they pit at different times. Measured on 2026 races, tire
    age has a spread of 2-7 laps at a given race lap and correlates only 0.22-0.76
    with it; if everyone pitted together the two effects would be one variable and
    nothing could separate them.

    The fit is `lap_time ~ driver + f(race_lap) + degradation(age, compound)`,
    with `f` a piecewise-linear spline so its shape is measured rather than
    assumed, and the degradation terms present only to stop `f` absorbing them.

    Returns f evaluated at laps 0..max, normalised to f(0) = 0.
    """
    lap_max = int(df["lap_number"].max())
    lap = df["lap_number"].to_numpy(dtype=float)
    knots = np.linspace(1, lap_max, n_knots + 2)[1:-1]

    drivers = pd.get_dummies(df["driver"], prefix="D").to_numpy(dtype=float)
    evo = [lap] + [np.maximum(lap - k, 0.0) for k in knots]
    compounds = pd.get_dummies(df["compound"], prefix="C").to_numpy(dtype=float)
    deg = [
        compounds[:, j] * df["tyre_life"].to_numpy(dtype=float) for j in range(compounds.shape[1])
    ]

    x = np.column_stack([drivers, *evo, *deg])
    y = df["lap_time"].to_numpy(dtype=float)
    ok = np.isfinite(x).all(axis=1) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.shape[0] < 5 * x.shape[1]:  # too few laps to identify this many terms
        return np.zeros(lap_max + 2)

    coef = np.linalg.lstsq(x.T @ x + 1e-6 * np.eye(x.shape[1]), x.T @ y, rcond=None)[0]
    ev = coef[drivers.shape[1] : drivers.shape[1] + len(evo)]

    grid = np.arange(0, lap_max + 2, dtype=float)
    f = ev[0] * grid + sum(
        e * np.maximum(grid - k, 0.0) for e, k in zip(ev[1:], knots, strict=False)
    )
    return f - f[0]


def _track_temp_series(session) -> tuple[np.ndarray, np.ndarray] | None:
    weather = getattr(session, "weather_data", None)
    if weather is None or len(weather) == 0 or "TrackTemp" not in weather:
        return None
    t = weather["Time"].dt.total_seconds().to_numpy(dtype=float)
    temp = weather["TrackTemp"].to_numpy(dtype=float)
    ok = np.isfinite(t) & np.isfinite(temp)
    if ok.sum() < 2:
        return None
    return t[ok], temp[ok]


def _is_green(track_status) -> bool:
    """Only green-flag laps are kept.

    A safety car or a yellow flag changes the lap time by several seconds for
    reasons that have nothing to do with the tire.
    """
    if track_status is None or (isinstance(track_status, float) and np.isnan(track_status)):
        return False
    return str(track_status).strip() == "1"


class _Warnings(logging.Handler):
    """Collects what FastF1 logs while loading, to explain a failed load."""

    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage().strip()
        if message and message not in self.messages:
            self.messages.append(message)


def load_session(cfg: DataConfig, progress: LoadProgress | None = None, force: bool = False):
    """Download (or read from cache) the requested session.

    When FastF1 cannot download a session it only logs the reason and leaves
    the session empty; the first access to its laps then fails with "The data
    you are trying to access has not been loaded yet", which hides the cause.
    So the load is checked here and the logged reason is raised instead.
    """
    fastf1 = _require_fastf1()
    root = race_library.cache_root(cfg.cache_dir)
    # FastF1 refuses to use a cache directory that does not exist yet.
    root.mkdir(parents=True, exist_ok=True)
    # `force` downloads everything again, over what is cached. Set every time,
    # both ways, like offline mode below: FastF1 keeps it globally.
    if hasattr(fastf1.Cache, "configure"):  # FastF1 >= 3.9
        fastf1.Cache.configure(cache_dir=str(root), force_renew=force)
    else:  # deprecated since 3.9, warns on 3.10
        fastf1.Cache.enable_cache(str(root), force_renew=force)
    # Set every time, both ways: the setting is global to FastF1.
    fastf1.Cache.offline_mode(cfg.offline_only)
    if not cfg.offline_only:
        return _load(fastf1, cfg, progress)
    try:
        return _load(fastf1, cfg, progress)
    except Exception as exc:
        raise NotDownloaded(
            f"{cfg.year} {cfg.gp} {cfg.session} is not downloaded, and only downloaded races "
            "may be used (offline mode)"
        ) from exc
    finally:
        fastf1.Cache.offline_mode(False)


# Names that mean one event but match none, or several, by themselves.
_EVENT_ALIASES = {
    "great-britain": "British Grand Prix", "britain": "British Grand Prix",
    "united-kingdom": "British Grand Prix", "uk": "British Grand Prix",
    "spain": "Spanish Grand Prix", "italy": "Italian Grand Prix",
    "usa": "United States Grand Prix", "united-states": "United States Grand Prix",
    "cota": "United States Grand Prix", "brazil": "São Paulo Grand Prix",
    "interlagos": "São Paulo Grand Prix", "mexico": "Mexico City Grand Prix",
    "abu-dhabi": "Abu Dhabi Grand Prix", "yas-marina": "Abu Dhabi Grand Prix",
}


def resolve_event(schedule: pd.DataFrame, year: int, gp: str) -> int:
    """The round of the season `gp` names, matched exactly, never guessed.

    FastF1's own lookup is fuzzy and returns its closest match: with a
    calendar that changed, "Imola" in 2026 silently gives Monza, and "Great
    Britain" stops matching once the country is listed as "United Kingdom".
    Here a name must equal an event's name (with or without "Grand Prix"), its
    location, its official name, an alias above, or, failing those, its
    country; no match or several is an error that lists the season's races.
    """
    wanted = race_library.slug(gp)
    events = schedule[schedule["RoundNumber"] > 0]  # no pre-season testing

    def names(row) -> set[str]:
        event = str(row["EventName"])
        return {race_library.slug(n) for n in (
            event, event.replace("Grand Prix", ""), row.get("Location", ""),
            row.get("OfficialEventName", ""))
            if isinstance(n, str) and n}

    alias = race_library.slug(_EVENT_ALIASES.get(wanted, ""))
    tiers = (
        [r for _, r in events.iterrows() if wanted in names(r)],
        [r for _, r in events.iterrows() if alias and alias == race_library.slug(r["EventName"])],
        [r for _, r in events.iterrows() if wanted == race_library.slug(r.get("Country", ""))],
    )
    for matches in tiers:
        if len(matches) == 1:
            return int(matches[0]["RoundNumber"])
        if len(matches) > 1:
            found = ", ".join(f"{r['EventName']} ({r['Location']})" for r in matches)
            raise UnknownRace(f"'{gp}' matches several races of {year}: {found}. "
                               "Use the city or the event name instead.")
    season = ", ".join(f"{r['Location']}" for _, r in events.iterrows())
    raise UnknownRace(f"There is no race called '{gp}' in {year}. That season's races: {season}")


def _load(fastf1, cfg: DataConfig, progress: LoadProgress | None):
    schedule = fastf1.get_event_schedule(cfg.year, include_testing=False)
    session = fastf1.get_session(cfg.year, resolve_event(schedule, cfg.year, cfg.gp), cfg.session)
    collected = _Warnings()
    forward = _ForwardFastF1(progress or _SILENT)
    logger = logging.getLogger("fastf1")
    logger.addHandler(collected)
    logger.addHandler(forward)
    try:
        session.load(laps=True, telemetry=True, weather=True, messages=False)
    finally:
        logger.removeHandler(collected)
        logger.removeHandler(forward)
    try:
        session.laps  # noqa: B018 -- raises if the laps never arrived
    except Exception as exc:
        raise RuntimeError(_load_failure(cfg, collected.messages)) from exc
    return session


def _load_failure(cfg: DataConfig, messages: list[str]) -> str:
    said = " | ".join(messages[:6]) or "nothing"
    if any("authenticat" in m.lower() or "credentials" in m.lower() for m in messages):
        # Since late 2026 livetiming.formula1.com answers 401 without a signed-in
        # F1 TV account; FastF1 3.9 signs in with these two variables.
        return (
            f"FastF1 could not download {cfg.year} {cfg.gp} {cfg.session}: Formula 1 now "
            "serves its timing data only to a signed-in account with an active F1 TV "
            "subscription. Sign in to that account (in the interface: the F1 TV box of the "
            "sidebar; on the command line: the environment variables F1_USERNAME and "
            "F1_PASSWORD; FastF1 3.9 or newer) and start again. Races already in the cache "
            f"still load without signing in. FastF1 said: {said}"
        )
    return (
        f"FastF1 could not download {cfg.year} {cfg.gp} {cfg.session} (FastF1 said: {said}). "
        "Usual causes: no connection to the F1 servers (livetiming.formula1.com and "
        "api.jolpi.ca), an outdated FastF1 (pip install -U fastf1), or a session that "
        "has not been run yet"
    )


def build_dataset(
    cfg: DataConfig, phys: PhysicsConfig, session=None, progress: LoadProgress | None = None
) -> StintDataset:
    """Build the stint set of one session.

    Four steps: per-lap features from telemetry, non-dimensionalisation,
    race-lap correction (fuel burn + track evolution), and assembly of stints.
    The first, slow one comes from the race library when the session was used
    before (see `race_laps`); the other three take seconds.
    """
    if session is not None:
        record = extract_race_laps(cfg, session, progress)
    else:
        record = race_laps(cfg, progress)
    return dataset_from_laps(record, cfg)


# --------------------------------------------------------------------------
# Step 1: raw per-lap features, once per session (the race library)
# --------------------------------------------------------------------------
def race_laps(
    cfg: DataConfig, progress: LoadProgress | None = None, force: bool = False
) -> RaceLaps:
    """The session's per-lap table: from the library, or downloaded and processed once.

    A library entry holds every driver and every set, so it serves any later
    choice of drivers, filters or references without touching FastF1: no
    download, no telemetry processing, no F1 TV account.

    A session FastF1 only partly downloaded is completed: what is in its cache
    is reused and only the missing feeds are fetched. `force` ignores both the
    library and FastF1's cache and downloads the session again from scratch.
    """
    progress = progress or _SILENT
    root = race_library.cache_root(cfg.cache_dir)
    path = None if force else race_library.find(root, cfg.year, cfg.gp, cfg.session)
    record = race_library.load(path) if path is not None else None
    if record is not None and race_library.is_empty(record.summary()):
        # Saved by an earlier version from a download that never arrived:
        # worthless, so it is fetched again (or skipped when offline).
        print(f"  [library] {cfg.year} {cfg.gp} {cfg.session}: the saved entry has no "
              "telemetry, ignoring it")
        record = None
    missing = record.missing(cfg.drivers) if record is not None else []
    if record is not None and not missing:
        progress.step("library", 1.0)
        print(f"  [library] {cfg.year} {cfg.gp} {cfg.session}: read from "
              f"{path.relative_to(root)}, nothing downloaded")
        return record
    if missing:
        print(f"  [library] {cfg.year} {cfg.gp} {cfg.session}: processing "
              f"{', '.join(missing)} from the downloaded session (nothing to download)")
    progress.step("download", 0.0)
    try:
        session = load_session(cfg, progress, force)
        _check_complete(cfg, session, root)
        if missing:
            record = _add_drivers(record, cfg, session, missing, progress)
        else:
            record = extract_race_laps(cfg, session, progress, only=cfg.drivers)
        if race_library.is_empty(record.summary()):
            if record.processed is not None:  # the session is fine: those drivers are not
                raise NoDriverLaps(f"{cfg.year} {cfg.gp} {cfg.session}: no lap with telemetry "
                                   f"for {', '.join(cfg.drivers)}; choose other drivers")
            raise RuntimeError(f"{cfg.year} {cfg.gp} {cfg.session}: FastF1 returned no lap "
                               "with telemetry; nothing to save")
    except (LoadCancelled, NotDownloaded, UnknownRace, NoDriverLaps):
        raise  # stopped, offline, or a misspelt name: nothing went wrong with the race
    except Exception as exc:
        race_library.record_failure(root, cfg.year, cfg.gp, cfg.session, str(exc))
        raise
    progress.step("save", 0.97)
    saved = race_library.save(record, root)
    race_library.clear_failure(root, cfg.year, cfg.gp, cfg.session,
                               record.event_name, record.location)
    print(f"  [library] {cfg.year} {cfg.gp} {cfg.session}: saved to {saved.relative_to(root)}, "
          "later trainings reuse it")
    return record


def _check_complete(cfg: DataConfig, session, root) -> None:
    """Refuse a session FastF1 could not fully download.

    FastF1 does not fail when a feed is missing (offline, no F1 TV account,
    connection lost): it warns and returns a session without tires, telemetry
    or positions, which would be processed into an empty entry and saved as if
    it were complete. The feeds it actually has are the files in its cache.
    """
    raw = str(getattr(session, "api_path", "") or "").removeprefix("/static/")
    folder = root / raw if raw else None
    if folder is None or not folder.is_dir() or not any(folder.glob("*.ff1pkl")):
        return  # no cache folder to judge by (not a regular FastF1 session)
    missing = [f for f in race_library.CORE_FEEDS if not (folder / f"{f}.ff1pkl").exists()]
    if not missing:
        return
    what = ", ".join(missing)
    if cfg.offline_only:
        raise NotDownloaded(f"{cfg.year} {cfg.gp} {cfg.session} is only partly downloaded "
                            f"(missing: {what}), and only downloaded races may be used")
    raise RuntimeError(f"Incomplete download of {cfg.year} {cfg.gp} {cfg.session}: FastF1 got no "
                       f"{what}. Usual cause: no F1 TV account signed in, or the connection "
                       "dropped. Sign in and use «Terminar de descargar».")


def extract_race_laps(
    cfg: DataConfig, session, progress: LoadProgress | None = None, only: Sequence[str] = ()
) -> RaceLaps:
    """Every clean lap of every driver (or of `only`), with its telemetry proxies.

    The fresh-tire filter is deliberately not applied here but in
    `dataset_from_laps`: that is what lets one download serve every later
    setting. Laps on used sets are processed too, flagged by `fresh_tyre`.

    FastF1 downloads a session whole, every car at once; what `only` saves is
    the processing of the other drivers' telemetry, the slow part. They are
    processed later, from FastF1's cache, if a training asks for them (see
    `race_laps`). Lap times are kept for every driver: the race-lap
    correction compares all the cars.
    """
    laps = session.laps
    if laps is None or len(laps) == 0:
        raise RuntimeError("The session contains no loaded laps")
    total_laps = int(getattr(session, "total_laps", 0) or laps["LapNumber"].max())
    drivers = sorted(str(d) for d in laps["Driver"].dropna().unique())
    # Drivers asked for but not in this session are ignored; with none left,
    # everyone is processed, as before there was a choice.
    todo = [d for d in drivers if d in set(only)] or drivers
    any_set = replace(cfg, only_fresh_tyres=False)
    records, rejected = _drivers_records(session, todo, any_set, progress or _SILENT)

    timing = _lap_timing(laps, any_set)
    event = getattr(session, "event", None)
    date = getattr(session, "date", None)
    api_path = str(getattr(session, "api_path", "") or "")
    return RaceLaps(
        year=int(cfg.year),
        gp=cfg.gp,
        session=cfg.session,
        total_laps=total_laps,
        drivers=drivers,
        features=pd.DataFrame.from_records(records),
        timing=timing,
        rejected=rejected,
        event_name=str(event["EventName"]) if event is not None else "",
        location=str(event["Location"]) if event is not None else "",
        date=date.strftime("%Y-%m-%d") if pd.notna(date) and hasattr(date, "strftime") else "",
        raw_dir=api_path.removeprefix("/static/"),
        processed=None if todo == drivers else todo,
    )


def _drivers_records(
    session, drivers: Sequence[str], cfg: DataConfig, progress: LoadProgress
) -> tuple[list[dict], dict[str, dict[str, int]]]:
    """The processed laps of `drivers` and, per driver, why the others were dropped."""
    results = _process_drivers(session, session.laps, list(drivers),
                               _track_temp_series(session), cfg, progress)
    records: list[dict] = []
    rejected: dict[str, dict[str, int]] = {}
    for driver in drivers:  # always in driver order, however the work was split
        driver_records, driver_rejected = results[driver]
        records += driver_records
        if driver_rejected:
            rejected[driver] = driver_rejected
    return records, rejected


def _add_drivers(
    record: RaceLaps, cfg: DataConfig, session, drivers: Sequence[str], progress: LoadProgress
) -> RaceLaps:
    """`record` with the telemetry of `drivers` processed and added."""
    any_set = replace(cfg, only_fresh_tyres=False)
    records, rejected = _drivers_records(session, drivers, any_set, progress)
    features = pd.concat([record.features, pd.DataFrame.from_records(records)],
                         ignore_index=True)
    if "driver" in features:
        features = features.sort_values("driver", kind="stable").reset_index(drop=True)
    done = set(record.processed or ()) | set(drivers)
    return replace(
        record,
        features=features,
        rejected={**record.rejected, **rejected},
        processed=None if done >= set(record.drivers) else sorted(done),
    )


def _driver_laps(driver: str, laps, weather, cfg: DataConfig) -> tuple[list[dict], dict[str, int]]:
    """One driver's clean laps with their telemetry proxies, and why the rest were dropped."""
    records: list[dict] = []
    rejected: dict[str, int] = {}
    for _, lap in laps.iterrows():
        reason = _rejection_reason(lap, cfg)
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue
        record = _lap_record(driver, lap, weather)
        fresh = bool(lap.get("FreshTyre", True))
        if record is None:
            records.append({"driver": driver, "fresh_tyre": fresh, "has_telemetry": False})
        else:
            records.append({**record, "fresh_tyre": fresh, "has_telemetry": True})
    return records, rejected


def _workers(n_drivers: int) -> int:
    """Processes for the telemetry: one per core, `TIREPINN_WORKERS` to override."""
    import os

    wanted = os.environ.get("TIREPINN_WORKERS", "").strip()
    n = int(wanted) if wanted.isdigit() else (os.cpu_count() or 1)
    return max(1, min(n, n_drivers, 16))


def _process_drivers(session, laps, drivers, weather, cfg, progress: LoadProgress) -> dict:
    """`_driver_laps` for every driver, in parallel processes when possible.

    Processing the telemetry is pure CPU work in pandas, one driver
    independent of the next, so it splits across cores. Each worker gets only
    its driver's laps and telemetry (see `_driver_job`), never the session.
    If processes cannot be used, the same work runs here, one driver at a time.
    """
    def report(done: int, driver: str) -> None:  # `done` drivers finished so far
        progress.step("telemetry", 0.45 + 0.5 * done / len(drivers),
                      driver=driver, k=done, n=len(drivers))

    jobs = _driver_jobs(session, laps, drivers, weather, cfg)
    n_workers = _workers(len(drivers))
    if jobs is not None and n_workers > 1:
        try:
            return _run_parallel(jobs, n_workers, report)
        except LoadCancelled:
            raise
        except Exception as exc:  # no processes on this system: do it here instead
            print(f"  parallel processing unavailable ({type(exc).__name__}: {exc}); "
                  "continuing on one core")

    results = {}
    for k, driver in enumerate(drivers):
        report(k, driver)
        results[driver] = _driver_laps(driver, laps[laps["Driver"] == driver], weather, cfg)
    return results


def _driver_jobs(session, laps, drivers, weather, cfg) -> dict | None:
    """Per driver, the arguments of `_driver_job`, as plain picklable data.

    None when the session is not a FastF1 one with telemetry loaded.
    """
    try:
        car_data, pos_data, t0 = session.car_data, session.pos_data, session.t0_date
    except Exception:
        return None
    jobs = {}
    for driver in drivers:
        own = pd.DataFrame(laps[laps["Driver"] == driver])
        number = str(own["DriverNumber"].iloc[0]) if "DriverNumber" in own and len(own) else ""
        car = pd.DataFrame(car_data[number]) if number in car_data else None
        pos = pd.DataFrame(pos_data[number]) if number in pos_data else None
        jobs[driver] = (driver, number, own, car, pos, t0, weather, cfg)
    return jobs


class _OneDriverSession:
    """What FastF1's `Lap` and `Telemetry` read from a session, for one driver."""

    def __init__(self, t0_date, number: str, car, pos):
        self.t0_date = t0_date
        self.car_data = {number: car} if car is not None else {}
        self.pos_data = {number: pos} if pos is not None else {}


def _driver_job(driver, number, laps_df, car_df, pos_df, t0_date, weather, cfg):
    """Runs in a worker process: rebuilds the driver's FastF1 objects and processes them."""
    import fastf1.core as fc

    source = _OneDriverSession(t0_date, number, None, None)
    if car_df is not None:
        source.car_data[number] = fc.Telemetry(car_df, session=source, driver=number)
    if pos_df is not None:
        source.pos_data[number] = fc.Telemetry(pos_df, session=source, driver=number)
    return _driver_laps(driver, fc.Laps(laps_df, session=source), weather, cfg)


def _run_parallel(jobs: dict, n_workers: int, report) -> dict:
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed

    # Never "fork": the interface calls this from a thread, and forking a
    # threaded process can deadlock. "forkserver" starts faster than "spawn".
    method = "forkserver" if "forkserver" in mp.get_all_start_methods() else "spawn"
    results: dict = {}
    pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context(method))
    try:
        futures = {pool.submit(_driver_job, *args): driver for driver, args in jobs.items()}
        report(0, f"{n_workers} processes in parallel")
        for done, future in enumerate(as_completed(futures), 1):
            driver = futures[future]
            results[driver] = future.result()
            report(done, driver)
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    return results


def dataset_from_laps(record: RaceLaps, cfg: DataConfig) -> StintDataset:
    """Steps 2-4 on a library entry: filters, normalisation, correction, stints."""
    drivers = list(cfg.drivers) if cfg.drivers else list(record.drivers)
    df, rejected = _select_laps(record, drivers, cfg)
    df = _add_normalised_context(df, cfg)
    # The race-lap effect is measured on every driver even when only a few are
    # kept: it is identified by comparing cars, and needs only lap times.
    if cfg.drivers:
        timing = record.timing
        if cfg.only_fresh_tyres:
            timing = timing[timing["fresh_tyre"].astype(bool)]
        timing = timing.drop(columns="fresh_tyre").reset_index(drop=True)
    else:
        timing = df
    total_laps = record.total_laps
    df["lap_time_corr"] = df["lap_time"] - _race_lap_correction(df, timing, cfg, total_laps)

    stints = []
    run_lengths = []
    for (driver, stint_no), group in df.groupby(["driver", "stint"], sort=True):
        run_lengths.append(len(group))
        stint = _assemble_stint(str(driver), int(stint_no), group, cfg)
        if stint is not None:
            stints.append(stint)
    if not stints:
        raise RuntimeError(
            f"No stint has at least {cfg.min_stint_laps} valid laps: {len(df)} laps passed the "
            f"filters, in {len(run_lengths)} runs of at most {max(run_lengths)} laps "
            f"(rejected: {_describe(rejected)}). Lower the minimum stint length."
        )

    return StintDataset(
        stints=stints,
        source=f"fastf1:{cfg.year}-{cfg.gp}-{cfg.session}",
        meta={
            "total_laps": total_laps,
            "drivers": drivers,
            "fuel_effect_s_per_lap": cfg.fuel_effect_s_per_lap,
            "laps_after_filters": len(df),
            "laps_rejected": rejected,
        },
    )


def _select_laps(
    record: RaceLaps, drivers: Sequence[str], cfg: DataConfig
) -> tuple[pd.DataFrame, dict[str, int]]:
    """The laps of `drivers` that pass every filter, with the rejection counts.

    The counts are what tells, when a session yields nothing, which filter is to
    blame. A lap on a used set counts as such even without telemetry, as it did
    when the filter ran before the telemetry was fetched.
    """
    rejected: dict[str, int] = {}
    for driver in drivers:
        for reason, n in record.rejected.get(driver, {}).items():
            rejected[reason] = rejected.get(reason, 0) + n

    feats = record.features
    keep = pd.Series(dtype=bool)
    if not feats.empty:
        feats = feats[feats["driver"].isin(drivers)]
        fresh = feats["fresh_tyre"].astype(bool)
        used = ~fresh if cfg.only_fresh_tyres else pd.Series(False, index=feats.index)
        no_tel = ~used & ~feats["has_telemetry"].astype(bool)
        for reason, mask in (("used set", used), ("no telemetry", no_tel)):
            if mask.any():
                rejected[reason] = rejected.get(reason, 0) + int(mask.sum())
        keep = ~used & ~no_tel

    if not keep.any():
        raise RuntimeError(
            f"No lap survived the quality filters (rejected: {_describe(rejected)}). Try "
            "another session, more drivers, or relax `only_fresh_tyres`."
        )
    df = feats[keep].drop(columns=["fresh_tyre", "has_telemetry"]).reset_index(drop=True)
    return df.astype({"stint": int, "lap_number": int}), rejected


def _describe(rejected: dict[str, int]) -> str:
    return ", ".join(f"{n} {why}" for why, n in sorted(rejected.items(), key=lambda kv: -kv[1]))


def _lap_timing(laps, cfg: DataConfig) -> pd.DataFrame:
    """The clean laps of every driver, timing only, without telemetry.

    Enough to estimate the race-lap effect, and cheap: fetching and
    differentiating telemetry is what makes a race take minutes. `fresh_tyre`
    lets the fresh-tire filter be applied afterwards.
    """
    rows = []
    for _, lap in laps.iterrows():
        if _rejection_reason(lap, cfg) is not None:
            continue
        tyre_life = lap.get("TyreLife")
        rows.append({
            "driver": str(lap["Driver"]),
            "lap_number": int(lap["LapNumber"]),
            "tyre_life": float(tyre_life) if pd.notna(tyre_life) else np.nan,
            "compound": str(lap.get("Compound", "MEDIUM")).upper(),
            "lap_time": float(lap["LapTime"].total_seconds()),
            "fresh_tyre": bool(lap.get("FreshTyre", True)),
        })
    return pd.DataFrame.from_records(
        rows, columns=["driver", "lap_number", "tyre_life", "compound", "lap_time", "fresh_tyre"]
    )


def _rejection_reason(lap, cfg: DataConfig) -> str | None:
    """Why a lap does not reflect the tire, or None if it is a clean lap.

    Rejected: laps without a time or flagged inaccurate, laps under a safety car
    or yellow flag, in- and out-laps, deleted laps, laps without a stint number,
    and (optionally) laps on a used set, because d(0) = 0 only holds for a
    brand-new tire.
    """
    if pd.isna(lap.get("LapTime")) or not bool(lap.get("IsAccurate", False)):
        return "no time or inaccurate"
    if not _is_green(lap.get("TrackStatus")):
        return "not green flag"
    if pd.notna(lap.get("PitInTime")) or pd.notna(lap.get("PitOutTime")):
        return "in/out lap"
    if bool(lap.get("Deleted", False)):
        return "deleted"
    if pd.isna(lap.get("Stint")):
        return "no stint number"
    # `bool(...)` rather than `is False`: depending on the pandas version the
    # value can arrive as a Python bool or as numpy.bool_, and with `is` the
    # filter would silently fail in the second case.
    if cfg.only_fresh_tyres and not bool(lap.get("FreshTyre", True)):
        return "used set"
    return None


def _lap_telemetry(lap):
    """Car telemetry and GPS position of one lap, merged on one timebase.

    This is `Lap.get_telemetry()` without its driver-ahead step, which is what
    made processing slow: for every lap it slices and integrates the distance
    of every other car, about a second per lap, a quarter of an hour per race.
    Nothing here uses the car ahead; speed, position and time come out
    identical, sample for sample, about 25 times faster.
    """
    pos = lap.get_pos_data(pad=1, pad_side="both")
    car = lap.get_car_data(pad=1, pad_side="both")
    return pos.merge_channels(car).slice_by_lap(lap, interpolate_edges=True)


def _lap_record(driver: str, lap, weather) -> dict | None:
    """Features of one lap, or None if its telemetry is missing or unusable."""
    try:
        tel = _lap_telemetry(lap)
    except Exception:
        return None
    dynamics = _lap_dynamics(tel)
    if dynamics is None:
        return None

    tyre_life = lap.get("TyreLife")
    return {
        "driver": driver,
        "stint": int(lap["Stint"]),
        "lap_number": int(lap["LapNumber"]),
        "tyre_life": float(tyre_life) if pd.notna(tyre_life) else np.nan,
        "compound": str(lap.get("Compound", "MEDIUM")).upper(),
        "lap_time": float(lap["LapTime"].total_seconds()),
        "track_temp": _track_temp_at(lap.get("LapStartTime"), weather),
        **dynamics,
    }


def _track_temp_at(lap_start, weather, default: float = 35.0) -> float:
    """Track temperature [C] when the lap started, interpolated from the weather feed."""
    start_s = lap_start.total_seconds() if pd.notna(lap_start) else np.nan
    if weather is None or not np.isfinite(start_s):
        return default
    times, temps = weather
    return float(np.interp(start_s, times, temps))


# --------------------------------------------------------------------------
# Step 2: non-dimensionalisation against fixed references
# --------------------------------------------------------------------------
def _add_normalised_context(df: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Add the dimensionless context columns the network consumes.

    The references are constants from `DataConfig`, not session statistics.
    That is what allows training across several races: a high-load circuit and
    a low-speed one land at different points of the context space, instead of
    both collapsing to 1.0.
    """
    df["q_fric"] = df["q_fric_raw"] / cfg.q_fric_ref
    df["load"] = df["load_raw"] / cfg.load_ref
    df["speed"] = df["speed_raw"] / cfg.speed_ref
    df["track_temp_norm"] = np.clip((df["track_temp"] - 20.0) / 40.0, 0.0, 1.0)
    df["compound_idx"] = df["compound"].map(lambda c: COMPOUND_INDEX.get(c, 0.5))
    return df


# --------------------------------------------------------------------------
# Step 3: race-lap correction (fuel burn + track evolution)
# --------------------------------------------------------------------------
# Below this many drivers `_estimate_race_lap_effect` is not identified. One car
# runs each set at a single race-lap offset, so tire age and race lap move
# together and the fit can split their sum any way it likes: on a simulated race
# a single driver gives errors of +-3.5 s over 25 laps, against +-0.25 s with
# two drivers and +-0.06 s with five.
MIN_DRIVERS_FOR_ESTIMATE = 3


def _race_lap_correction(
    df: pd.DataFrame, timing: pd.DataFrame, cfg: DataConfig, total_laps: int
) -> np.ndarray:
    """Seconds to subtract from each lap time to remove the race-lap effect.

    Uncorrected, the car speeding up as it lightens and as the track rubbers in
    looks like the opposite of degradation, and masks it entirely. By default the
    combined effect is measured per race (see `_estimate_race_lap_effect` for
    why the two parts cannot be separated and why one fixed number biases
    circuits differently); the fixed fuel figure is only a fallback, used too
    when there are too few drivers to estimate the effect.

    `timing` holds the laps the effect is estimated from (every driver), `df`
    the laps it is applied to (the drivers kept).
    """
    n_drivers = timing["driver"].nunique()
    if cfg.estimate_race_lap_effect and n_drivers < MIN_DRIVERS_FOR_ESTIMATE:
        print(
            f"  only {n_drivers} driver(s): the race-lap effect cannot be estimated, "
            f"using the fixed {cfg.fuel_effect_s_per_lap} s/lap fuel correction"
        )
    elif cfg.estimate_race_lap_effect:
        effect = _estimate_race_lap_effect(timing)
        idx = np.clip(df["lap_number"].to_numpy(dtype=int), 0, len(effect) - 1)
        return effect[idx]
    return cfg.fuel_effect_s_per_lap * (total_laps - df["lap_number"])


# --------------------------------------------------------------------------
# Step 4: assembling stints
# --------------------------------------------------------------------------
def _assemble_stint(
    driver: str, stint_no: int, group: pd.DataFrame, cfg: DataConfig
) -> Stint | None:
    """Turn one driver's laps on one set of tires into a `Stint`, or None if too short."""
    group = group.sort_values("lap_number")
    if len(group) < cfg.min_stint_laps:
        return None

    # Tire age: TyreLife accounts for already-used sets; if missing, fall back
    # to the position within the stint.
    life = group["tyre_life"].to_numpy(dtype=float)
    if not np.all(np.isfinite(life)):
        life = np.arange(1, len(group) + 1, dtype=float)

    # Origin of degradation: the tire's performance PEAK, not its first lap. A
    # new set comes out cold and gets faster for two or three laps before it
    # starts falling away. The model is monotone by construction and so cannot
    # represent that warm-up phase: it is discarded, and d = 0 is defined at the
    # peak. Without this anchoring every stint starts half a second offset from
    # the prediction, and that systematic conflict degenerates the parameter
    # estimates.
    times = group["lap_time_corr"].to_numpy()
    peak = int(np.argmin(times[: cfg.ref_window + 1]))

    times, life = times[peak:], life[peak:]
    delta = times - times[0]
    age = life - life[0] + 1.0  # the peak becomes lap 1 of the stint

    keep = delta <= cfg.max_delta_s  # discards traffic and driver errors
    if keep.sum() < cfg.min_stint_laps:
        return None

    # The context is summarised over the laps that actually enter the fit, not
    # over the whole group: the warm-up laps were already discarded and must
    # not influence the median that represents the stint.
    used = group.iloc[peak:][keep]
    context = np.array(
        [
            float(used["q_fric"].median()),
            float(used["load"].median()),
            float(used["speed"].median()),
            float(used["track_temp_norm"].median()),
            float(used["compound_idx"].iloc[0]),
        ]
    )
    return Stint(
        stint_id=f"{driver}-S{stint_no}",
        driver=driver,
        compound=str(used["compound"].iloc[0]),
        laps=age[keep],
        delta=delta[keep],
        context=context,
        race_laps=group["lap_number"].to_numpy()[peak:][keep],
    )


# --------------------------------------------------------------------------
# Several races, with an on-disk cache
# --------------------------------------------------------------------------
def _dataset_cache_path(cfg: DataConfig, gps: Sequence[str]) -> Path:
    """Cache file for one (year, session, races) combination.

    Keyed by a hash of everything that changes the result, so a config change
    silently invalidates the cache instead of returning a stale dataset.

    Caching happens **per race**, not only for the combined set. Parsing one
    season takes the better part of an hour, and caching only the final result
    means any interruption throws all of it away. With per-race entries a run
    can be stopped and resumed, and adding a race to the list only costs that
    race.
    """
    key = repr(
        (
            cfg.year,
            cfg.session,
            tuple(gps),
            tuple(cfg.drivers),
            cfg.fuel_effect_s_per_lap,
            cfg.estimate_race_lap_effect,
            cfg.q_fric_ref,
            cfg.load_ref,
            cfg.speed_ref,
            cfg.min_stint_laps,
            cfg.ref_window,
            cfg.max_delta_s,
            cfg.only_fresh_tyres,
            # Datasets for a subset of drivers cached before the race-lap effect
            # was measured on every driver carry a wrong correction: new key.
            "all-driver-timing" if cfg.drivers else "",
        )
    )
    digest = hashlib.sha1(key.encode()).hexdigest()[:12]
    return (
        race_library.cache_root(cfg.cache_dir) / "datasets" / f"{cfg.year}-{cfg.session}-{len(gps)}races-{digest}.pkl"
    )


_SCHEDULES: dict[tuple, object] = {}


def _schedule(cfg: DataConfig):
    """FastF1's calendar of the season (from its cache when possible), or None."""
    key = (cfg.year, cfg.cache_dir, cfg.offline_only)
    if key not in _SCHEDULES:
        try:
            fastf1 = _require_fastf1()
            root = race_library.cache_root(cfg.cache_dir)
            root.mkdir(parents=True, exist_ok=True)
            if hasattr(fastf1.Cache, "configure"):
                fastf1.Cache.configure(cache_dir=str(root))
            else:
                fastf1.Cache.enable_cache(str(root))
            fastf1.Cache.offline_mode(cfg.offline_only)
            try:
                _SCHEDULES[key] = fastf1.get_event_schedule(cfg.year, include_testing=False)
            finally:
                fastf1.Cache.offline_mode(False)
        except Exception:
            return None  # not cached and offline, or no connection: no deduplication
    return _SCHEDULES[key]


def _event_of(cfg: DataConfig, gp: str) -> str:
    """The event a race name stands for ("Monza" and "Italian Grand Prix" alike)."""
    root = race_library.cache_root(cfg.cache_dir)
    wanted = race_library.slug(gp)
    for _, meta in race_library._summaries(root, cfg.year):
        names = {race_library.slug(meta.get(k) or "") for k in ("gp", "event_name", "location")}
        if wanted in names and meta.get("event_name"):
            return race_library.slug(meta["event_name"])
    schedule = _schedule(cfg)
    if schedule is not None:
        try:
            rnd = resolve_event(schedule, cfg.year, gp)
            return race_library.slug(schedule[schedule["RoundNumber"] == rnd].iloc[0]["EventName"])
        except Exception:
            pass
    return wanted


def dedupe_races(cfg: DataConfig, gps: Sequence[str]) -> tuple[list[str], dict[str, str]]:
    """The list without names for an event already in it, and which were dropped.

    "Bahrain" and "Bahrain Grand Prix", or "Spain" and "Madrid" in 2026, are one
    race: loaded twice it would count double in training and, in held-out mode,
    sit on both sides of the split. The first name in the list is kept.
    """
    kept: dict[str, str] = {}  # event -> first name
    unique, aliases = [], {}
    for gp in dict.fromkeys(gps):
        event = _event_of(cfg, gp)
        if event in kept:
            aliases[gp] = kept[event]
        else:
            kept[event] = gp
            unique.append(gp)
    return unique, aliases


def build_one(
    cfg: DataConfig, phys: PhysicsConfig, progress: LoadProgress | None = None
) -> StintDataset:
    """`build_dataset` for a single race, reported to `progress` like one of several."""
    progress = progress or _SILENT
    root = race_library.cache_root(cfg.cache_dir)
    origin = "library" if race_library.find(root, cfg.year, cfg.gp, cfg.session) else "download"
    progress.race_start(cfg.gp, cfg.session, 1, 1)
    started = time.perf_counter()
    try:
        data = build_dataset(cfg, phys, progress=progress)
    except LoadCancelled:
        raise
    except NotDownloaded as exc:
        progress.race_skipped(cfg.gp, cfg.session, str(exc))
        raise
    except Exception as exc:
        progress.race_failed(cfg.gp, cfg.session, str(exc))
        raise
    progress.race_done(cfg.gp, cfg.session, len(data.stints), origin,
                       time.perf_counter() - started)
    return data


def build_multi_dataset(
    cfg: DataConfig,
    phys: PhysicsConfig,
    gps: Sequence[str],
    use_cache: bool = True,
    progress: LoadProgress | None = None,
) -> StintDataset:
    """Combine several races into a single dataset.

    This is the recommended way to train on real data. Within a single race the
    context variables barely vary (same circuit, same weather), so the network
    cannot learn how degradation responds to conditions: it only sees the effect
    of compound and time. With several races the context space is genuinely
    populated.

    Parsing telemetry is by far the slowest step -- minutes per race, since every
    lap is fetched and differentiated individually. The assembled dataset is
    cached to disk so that retraining, or changing a network hyperparameter, does
    not pay that cost again.

    Races are done one after another, each saved before the next starts: a
    stopped or failed load keeps every race it finished. `progress` follows
    it race by race.
    """
    progress = progress or _SILENT
    codes = race_codes(gps)
    unique, aliases = dedupe_races(cfg, gps)
    for i, (gp, same_as) in enumerate(aliases.items(), 1):
        print(f"  {gp}: same race as {same_as}, not loaded twice")
        progress.race_start(gp, cfg.session, i, len(gps))
        progress.race_duplicate(gp, cfg.session, same_as)
    cache_path = _dataset_cache_path(cfg, unique)
    if use_cache and cache_path.exists():
        data = _read_pickle(cache_path)
        print(f"  [cache] {len(data)} stints read from {cache_path.name}")
        for i, gp in enumerate(unique, 1):
            prefix = f"{codes[gp]}-"
            progress.race_start(gp, cfg.session, i, len(unique))
            progress.race_done(gp, cfg.session,
                               sum(s.stint_id.startswith(prefix) for s in data.stints),
                               "library", 0.0)
        data.meta.update(codes=codes, aliases=aliases)
        return data
    gps = unique

    all_stints: list[Stint] = []
    sources, failures = [], []

    for i, gp in enumerate(gps, 1):
        label = f"  [{i}/{len(gps)}] {gp}"
        race_cfg = replace(cfg, gp=gp)
        race_cache = _dataset_cache_path(race_cfg, [gp])
        progress.race_start(gp, cfg.session, i, len(gps))
        started = time.perf_counter()
        if use_cache and race_cache.exists():
            part = _read_pickle(race_cache)
            origin = "library"
            print(f"{label}: {len(part.stints)} stints (cached)")
        else:
            root = race_library.cache_root(cfg.cache_dir)
            origin = "library" if race_library.find(root, cfg.year, gp, cfg.session) else "download"
            try:
                part = build_dataset(race_cfg, phys, progress=progress)
            except LoadCancelled:
                raise
            except NotDownloaded as exc:
                failures.append(f"{gp}: {exc}")
                print(f"{label}: skipped, not downloaded")
                progress.race_skipped(gp, cfg.session, str(exc))
                continue
            except Exception as exc:
                failures.append(f"{gp}: {exc}")
                print(f"{label}: FAILED ({exc})")
                progress.race_failed(gp, cfg.session, str(exc))
                continue
            if use_cache:
                _write_pickle(part, race_cache)
            print(f"{label}: {len(part.stints)} stints")
        progress.race_done(gp, cfg.session, len(part.stints), origin,
                           time.perf_counter() - started)

        # Prefix the race so stint ids stay unique across the season. A
        # one-race list shares its cache file with that race's own entry, which
        # then holds ids already prefixed: never prefix twice.
        prefix = f"{codes[gp]}-"
        for stint in part.stints:
            if not stint.stint_id.startswith(prefix):
                stint.stint_id = prefix + stint.stint_id
        all_stints.extend(part.stints)
        sources.append(part.source)

    if not all_stints:
        raise RuntimeError("No race produced valid stints:\n  " + "\n  ".join(failures))

    data = StintDataset(
        stints=all_stints,
        source=" + ".join(sources),
        meta={"races": list(gps), "failures": failures, "codes": codes, "aliases": aliases},
    )
    # A race that failed (no connection, no F1 TV account...) must be retried
    # next time, not frozen out by a combined entry that lacks it.
    if use_cache and not failures:
        _write_pickle(data, cache_path)
    return data


# --------------------------------------------------------------------------
# Practice -> race: train on Friday, predict Sunday
# --------------------------------------------------------------------------
# Context components a team only knows from running the car: frictional energy,
# mechanical load and speed. In the race split they come from practice, never
# from the race itself. Track temperature (a weather forecast) and the compound
# stay the race's own.
CAR_CONTEXT = (0, 1, 2)


def _tag_session(data: StintDataset, session: str) -> None:
    """SAU-PIA-S3 -> SAU-FP2-PIA-S3, so practice and race ids never collide."""
    for stint in data.stints:
        race, rest = stint.stint_id.split("-", 1)
        stint.stint_id = f"{race}-{session}-{rest}"


def build_practice_to_race(
    cfg: DataConfig,
    phys: PhysicsConfig,
    gps: Sequence[str],
    practice_sessions: Sequence[str] = ("FP1", "FP2", "FP3"),
    use_cache: bool = True,
    practice_fresh_only: bool = False,
    progress: LoadProgress | None = None,
) -> tuple[StintDataset, StintDataset]:
    """Training stints from practice, test stints from the race of the same weekends.

    The question this answers is the one a strategist faces on Sunday morning:
    having seen Friday's long runs, how will each tire behave in the race? So
    the race stints are only used for what is known before they happen -- the
    compound, how many laps the stint lasts and the track temperature -- plus
    their observed lap times, to score the prediction. Their frictional energy,
    load and speed are replaced by the median of that circuit's practice
    stints: the race telemetry of the driver is never shown to the model.

    Practice uses a fixed fuel correction instead of the per-race estimate.
    `_estimate_race_lap_effect` identifies track evolution from cars on tires of
    different ages at the same race lap, which a practice session, with its
    scattered runs and varying fuel loads, does not provide.

    Practice also keeps laps on used sets unless `practice_fresh_only`. Teams
    split each set over several runs, so on a Friday nearly every run but the
    first on a set is on used tires, and the fresh-only filter leaves almost
    nothing. The price is that such a run starts with some wear while the model
    assumes d(0) = 0 at its peak lap.

    Races with no usable practice stint are dropped from the test set and
    listed in `meta["no_practice"]`.
    """
    train_parts, failures = [], []
    for session in practice_sessions:
        pcfg = replace(
            cfg,
            session=session,
            estimate_race_lap_effect=False,
            only_fresh_tyres=practice_fresh_only,
        )
        try:
            part = build_multi_dataset(pcfg, phys, gps, use_cache, progress)
        except RuntimeError as exc:
            print(f"  {session}: no usable stints ({exc})")
            failures.append(f"{session}: {exc}")
            continue
        _tag_session(part, session)
        train_parts.append(part)
    if not train_parts:
        raise RuntimeError(
            f"No practice session ({', '.join(practice_sessions)}) produced usable stints.\n"
            + "\n".join(failures)
        )
    train_stints = [s for part in train_parts for s in part.stints]

    race = build_multi_dataset(replace(cfg, session="R"), phys, gps, use_cache, progress)
    _tag_session(race, "R")

    by_race: dict[str, list[Stint]] = {}
    for stint in train_stints:
        by_race.setdefault(stint.stint_id.split("-", 1)[0], []).append(stint)
    car_context = {
        code: np.median(np.vstack([s.context for s in stints]), axis=0)
        for code, stints in by_race.items()
    }

    test_stints, no_practice = [], set()
    for stint in race.stints:
        code = stint.stint_id.split("-", 1)[0]
        if code not in car_context:
            no_practice.add(code)
            continue
        context = stint.context.copy()
        context[list(CAR_CONTEXT)] = car_context[code][list(CAR_CONTEXT)]
        stint.context = context
        test_stints.append(stint)
    if not test_stints:
        raise RuntimeError("None of the races has practice data to predict it from.")

    sessions = "+".join(practice_sessions)
    train = StintDataset(train_stints, f"fastf1:{cfg.year} {sessions}",
                         {"races": list(gps), "split": "train", "sessions": list(practice_sessions)})
    test = StintDataset(test_stints, f"fastf1:{cfg.year} R",
                        {"races": list(gps), "split": "test", "no_practice": sorted(no_practice)})
    return train, test


def _read_pickle(path: Path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _write_pickle(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(obj, fh)
