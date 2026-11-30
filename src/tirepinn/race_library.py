"""The library of downloaded races: each session is downloaded and processed once.

Turning a FastF1 session into training data has two slow steps: the download
(minutes, and since late 2026 only with a signed-in F1 TV account) and the
telemetry processing (minutes again: every lap is fetched and differentiated).
Neither depends on any training setting, so both are paid once per session and
the result is kept here, in `<cache>/laps/<year>/<race>-<session>.pkl`.

What is stored is the **per-lap table before any modelling choice**: every
clean lap of every driver with its telemetry proxies, used sets included, plus
the lap times the race-lap correction is estimated from. Choosing drivers,
the minimum stint length, the fresh-tire filter, the normalisation references
or the fuel correction all happen afterwards, in
`data_fastf1.dataset_from_laps`, in seconds. So any later training on a race in
the library, whatever its settings, neither downloads nor processes anything,
and needs no F1 TV account.

The cache folder is `cache/` at the project root wherever the program is
started from, or the folder in the `TIREPINN_CACHE` environment variable (to
keep it on another disk, or share it between copies of the project). FastF1's
own raw download cache lives in the same folder.

    python -m tirepinn.race_library      # list what is in the library
"""

from __future__ import annotations

import contextlib
import json
import os
import pickle
import re
import shutil
import time
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

# Bump when the per-lap table changes meaning: older entries are then ignored
# (and rebuilt from FastF1's raw cache, without downloading) instead of misread.
LAPS_VERSION = 1

ENV_VAR = "TIREPINN_CACHE"
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# FastF1 session names, as they appear in its cache folders, and our codes.
SESSION_CODES = {
    "Practice_1": "FP1", "Practice_2": "FP2", "Practice_3": "FP3",
    "Qualifying": "Q", "Sprint": "S", "Sprint_Qualifying": "SQ",
    "Sprint_Shootout": "SS", "Race": "R",
}


def cache_root(cache_dir: str = "cache") -> Path:
    """The cache folder, independent of the directory the program runs from.

    `TIREPINN_CACHE` wins; otherwise a relative `cache_dir` is taken from the
    project root, so the command line and the interface share one cache.
    """
    env = os.environ.get(ENV_VAR, "").strip()
    path = Path(env or cache_dir).expanduser()
    if path.is_absolute():
        return path
    base = PROJECT_ROOT if (PROJECT_ROOT / "pyproject.toml").exists() else Path.cwd()
    return base / path


def slug(text: str) -> str:
    """'São Paulo' -> 'sao-paulo': a file-name-safe, case-insensitive race key."""
    plain = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-") or "race"


@dataclass
class RaceLaps:
    """One session's per-lap table, before any modelling choice."""

    year: int
    gp: str                 # the name it was requested by, e.g. "Monza"
    session: str            # "R", "FP2", ...
    total_laps: int
    drivers: list[str]
    # One row per lap that passes every filter except the fresh-tire one, for
    # every driver: telemetry proxies plus `fresh_tyre` and `has_telemetry`.
    features: pd.DataFrame
    # Timing of the same laps for every driver, telemetry or not, to estimate
    # the race-lap effect (see data_fastf1._race_lap_correction).
    timing: pd.DataFrame
    # Laps rejected by the other filters: driver -> reason -> count.
    rejected: dict[str, dict[str, int]]
    event_name: str = ""    # FastF1's name, e.g. "Italian Grand Prix"
    location: str = ""      # e.g. "Monza"
    date: str = ""          # session date, YYYY-MM-DD
    raw_dir: str = ""       # FastF1's raw cache folder, relative to the cache root
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M"))

    @property
    def names(self) -> set[str]:
        """Every name this session can be asked for by."""
        return {slug(n) for n in (self.gp, self.event_name, self.location) if n}

    def summary(self) -> dict:
        return {
            "version": LAPS_VERSION, "year": self.year, "gp": self.gp, "session": self.session,
            "event_name": self.event_name, "location": self.location, "date": self.date,
            "raw_dir": self.raw_dir, "created": self.created, "total_laps": self.total_laps,
            "drivers": len(self.drivers),
            "laps": int(self.features["has_telemetry"].sum()) if len(self.features) else 0,
        }


# --------------------------------------------------------------------------
# Reading and writing
# --------------------------------------------------------------------------
def _folder(root: Path, year: int) -> Path:
    return root / "laps" / str(int(year))


def path_for(root: Path, year: int, gp: str, session: str) -> Path:
    return _folder(root, year) / f"{slug(gp)}-{session.upper()}.pkl"


def save(record: RaceLaps, root: Path) -> Path:
    """Store the record plus a small JSON summary that listing reads instead."""
    path = path_for(root, record.year, record.gp, record.session)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        # A plain dict rather than the dataclass, so renaming this module never
        # makes the library unreadable.
        pickle.dump({"version": LAPS_VERSION, **record.__dict__}, fh)
    tmp.replace(path)  # never leave a half-written entry behind
    path.with_suffix(".json").write_text(
        json.dumps(record.summary(), ensure_ascii=False, indent=1), encoding="utf-8"
    )
    return path


def load(path: Path) -> RaceLaps | None:
    """The record at `path`, or None if missing, unreadable or of an older version."""
    try:
        with open(path, "rb") as fh:
            raw = pickle.load(fh)
    except Exception:
        return None
    if not isinstance(raw, dict) or raw.pop("version", None) != LAPS_VERSION:
        return None
    try:
        return RaceLaps(**raw)
    except TypeError:
        return None


def _summaries(root: Path, year: int | None = None) -> Iterator[tuple[Path, dict]]:
    base = root / "laps"
    pattern = f"{int(year)}/*.json" if year is not None else "*/*.json"
    for meta_path in sorted(base.glob(pattern)):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        pkl = meta_path.with_suffix(".pkl")
        if meta.get("version") == LAPS_VERSION and pkl.exists():
            yield pkl, meta


def find(root: Path, year: int, gp: str, session: str) -> Path | None:
    """The library entry for this session, if there is one.

    Found by the name it was saved under or by FastF1's event name or location,
    so "Monza", "Italian Grand Prix" and "italian grand prix" find the same
    entry. An ambiguous name (two entries) finds nothing rather than a guess.
    """
    direct = path_for(root, year, gp, session)
    if direct.exists() and direct.with_suffix(".json").exists():
        return direct
    wanted = slug(gp)
    matches = [
        pkl for pkl, meta in _summaries(root, year)
        if meta.get("session", "").upper() == session.upper()
        and wanted in {slug(meta.get(k, "")) for k in ("gp", "event_name", "location")}
    ]
    return matches[0] if len(matches) == 1 else None


def delete(pkl: Path, root: Path, raw_too: bool = True) -> None:
    """Remove a library entry and, by default, FastF1's raw download of it."""
    meta_path = pkl.with_suffix(".json")
    raw_dir = ""
    if meta_path.exists():
        with contextlib.suppress(ValueError):
            raw_dir = json.loads(meta_path.read_text(encoding="utf-8")).get("raw_dir", "")
    for p in (pkl, meta_path):
        p.unlink(missing_ok=True)
    if raw_too and raw_dir:
        delete_raw(root / raw_dir, root)


def delete_raw(folder: Path, root: Path) -> None:
    """Remove one session folder of FastF1's raw cache, never anything outside it."""
    folder = folder.resolve()
    if folder.is_dir() and folder.is_relative_to(root.resolve()) and folder != root.resolve():
        shutil.rmtree(folder, ignore_errors=True)
        with contextlib.suppress(OSError):
            folder.parent.rmdir()  # the event folder, once its last session is gone


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


# --------------------------------------------------------------------------
# Listing
# --------------------------------------------------------------------------
def entries(root: Path) -> list[dict]:
    """Every session on disk, processed or only downloaded, newest season first.

    `status` is "ready" for a library entry (loads in seconds, offline) and
    "raw" for a session FastF1 downloaded but this library has not processed
    yet (loads without downloading, but processes its telemetry once).
    """
    rows, raw_seen = [], set()
    for pkl, meta in _summaries(root):
        raw = meta.get("raw_dir", "")
        raw_seen.add(raw.strip("/"))
        size = pkl.stat().st_size + (_size(root / raw) if raw and (root / raw).is_dir() else 0)
        rows.append({**meta, "status": "ready", "path": pkl, "size": size})
    rows += [r for r in raw_sessions(root) if r["raw_dir"] not in raw_seen]
    return sorted(rows, key=lambda r: (-int(r["year"]), r.get("date", ""), r["session"]))


def raw_sessions(root: Path) -> list[dict]:
    """Sessions in FastF1's own cache: <year>/<date>_<Event>/<date>_<Session>/."""
    rows = []
    for year_dir in sorted(root.glob("[12][0-9][0-9][0-9]")):
        for event_dir in sorted(p for p in year_dir.iterdir() if p.is_dir()):
            for session_dir in sorted(p for p in event_dir.iterdir() if p.is_dir()):
                # Only sessions whose lap timing arrived are worth offering.
                if not any(session_dir.glob("*.ff1pkl")):
                    continue
                date, _, event = event_dir.name.partition("_")
                s_date, _, s_name = session_dir.name.partition("_")
                code = SESSION_CODES.get(s_name)
                if code is None:
                    continue
                rows.append({
                    "year": int(year_dir.name), "gp": event.replace("_", " "),
                    "session": code, "event_name": event.replace("_", " "), "location": "",
                    "date": s_date or date, "laps": None, "drivers": None,
                    "raw_dir": f"{year_dir.name}/{event_dir.name}/{session_dir.name}",
                    "status": "raw", "path": session_dir, "size": _size(session_dir),
                })
    return rows


def availability(root: Path, year: int, gp: str, session: str) -> str | None:
    """"ready" (library), "raw" (only in FastF1's cache) or None (must be downloaded).

    A raw session is matched by its event name, through any library entry of
    the same weekend: "Hungary" finds FastF1's "Hungarian Grand Prix" folder
    once some session of that weekend was processed under that name.
    """
    if find(root, year, gp, session) is not None:
        return "ready"
    names = {slug(gp)}
    for _, meta in _summaries(root, year):
        known = {slug(meta.get(k, "")) for k in ("gp", "event_name", "location")}
        if slug(gp) in known and meta.get("event_name"):
            names.add(slug(meta["event_name"]))
    for row in raw_sessions(root):
        if (row["year"] == int(year) and row["session"] == session.upper()
                and slug(row["event_name"]) in names):
            return "raw"
    return None


def downloaded_races(root: Path, year: int) -> list[str]:
    """Names of the races of a season with any session on disk, one per weekend.

    A weekend processed under the name it was asked for ("Hungary") is listed
    by that name, not by FastF1's ("Hungarian Grand Prix").
    """
    names: dict[str, str] = {}  # event slug -> name to show
    for row in entries(root):
        if int(row["year"]) != int(year):
            continue
        key = slug(row.get("event_name") or row["gp"])
        if row["status"] == "ready" or key not in names:
            names[key] = row["gp"]
    return sorted(names.values())


def human_size(n_bytes: int) -> str:
    size = float(n_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def main() -> None:
    root = cache_root()
    rows = entries(root)
    print(f"Race library in {root}")
    if not rows:
        print("  empty: races are added the first time a training uses them")
        return
    for r in rows:
        state = "ready" if r["status"] == "ready" else "raw (processed on first use)"
        laps = f"{r['laps']} laps" if r.get("laps") is not None else ""
        print(f"  {r['year']}  {r['gp']:<26} {r['session']:<4} {laps:>10}  "
              f"{human_size(r['size']):>9}  {state}")
    print(f"  {len(rows)} sessions, {human_size(sum(r['size'] for r in rows))}")


if __name__ == "__main__":
    main()
