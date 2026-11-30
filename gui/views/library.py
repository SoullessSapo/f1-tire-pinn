"""🏎️ Carreras descargadas: the race library every training reuses.

Each session is downloaded and processed once (see tirepinn.race_library);
from then on it loads in seconds with any setting, offline and without an F1
TV account. This view lists what is on disk, sends a selection to the sidebar
to train on it, completes downloads that were cut off, downloads again from
scratch the sessions that failed, and deletes what is no longer needed.
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st
from session import busy, ss, start_fetch
from ui import empty, kpi

from tirepinn import f1account, race_library
from tirepinn.race_library import human_size

SESSIONS = ("R", "S", "FP1", "FP2", "FP3", "Q")  # the sidebar's session choices
FEEDS = {  # race_library.REQUIRED_FEEDS, in words
    "_extended_timing_data": "tiempos", "timing_app_data": "neumáticos",
    "car_data": "telemetría", "position_data": "posiciones GPS",
    "track_status_data": "banderas", "weather_data": "meteorología",
}


def _state(r: dict) -> str:
    if r.get("error"):
        return "❌ Dio error: " + r["error"]
    if r["status"] == "incomplete":
        return "⚠️ Incompleta: faltan " + ", ".join(FEEDS.get(f, f) for f in r.get("missing", []))
    if r["status"] == "raw":
        return "📦 Descargada, sin procesar"
    if race_library.is_empty(r):
        return "⚠️ Vacía: se guardó sin telemetría (descarga incompleta)"
    cov = race_library.coverage(r)
    if cov is not None and cov < race_library.MIN_TELEMETRY_COVERAGE:
        return f"⚠️ Lista, pero con telemetría en solo el {cov:.0%} de las vueltas"
    if race_library.is_partial(r):
        return (f"✅ Lista para {r['processed']} de {r['drivers']} pilotos: los demás se "
                "procesan cuando los pidas, sin descargar")
    return "✅ Lista"


def _root():
    return race_library.cache_root()


def _use(rows: list[dict]) -> None:
    """Put the selected races in the sidebar (runs before it is drawn again)."""
    year = max(r["year"] for r in rows)  # a training uses a single season
    chosen = [r for r in rows if r["year"] == year]
    gps = list(dict.fromkeys(r["gp"] for r in chosen))
    sessions = sorted({r["session"] for r in chosen})
    ss.source = "fastf1"
    ss.year = year
    ss.gps = gps
    note = f"Barra lateral: temporada {year}, {', '.join(gps)}."
    if len(sessions) == 1 and sessions[0] in SESSIONS:
        ss.session_code = sessions[0]
        note += f" Sesión {sessions[0]}."
    elif len(sessions) > 1:
        note += (f" Elegiste varias sesiones ({', '.join(sessions)}): si son prácticas y "
                 "carrera, usa «Prácticas → carrera» en «Cómo evaluar».")
    if len({r['year'] for r in rows}) > 1:
        note += f" Un entrenamiento usa una sola temporada: se tomó {year}."
    ss.library_note = note


def _clear_selection() -> None:
    """The table changes under a download or a delete: start the next pick afresh."""
    ss.library_gen = ss.get("library_gen", 0) + 1


def _delete(rows: list[dict]) -> None:
    _clear_selection()
    root = _root()
    for r in rows:
        if r["status"] == "ready":
            race_library.delete(r["path"], root)
        elif r["path"] is not None:
            race_library.delete_raw(r["path"], root)
        race_library.clear_failure(root, r["year"], r["gp"], r["session"], r.get("event_name", ""))
    ss.library_note = f"Borradas {len(rows)} sesiones del disco."


def _to_finish(rows: list[dict]) -> list[dict]:
    """Downloads that did not end: what is there is kept, the rest is fetched."""
    return [r for r in rows if r["status"] != "ready" or race_library.is_empty(r)
            or race_library.is_partial(r)]


def _to_redo(rows: list[dict]) -> list[dict]:
    """Only sessions with a problem: healthy ones are never downloaded again."""
    return [r for r in rows if race_library.has_problem(r)]


def _fetch(rows: list[dict], force: bool) -> None:
    _clear_selection()
    start_fetch([{"year": int(r["year"]), "gp": r["gp"], "session": r["session"], "force": force}
                 for r in rows])


def render() -> None:
    root = _root()
    rows = race_library.entries(root)
    note = ss.pop("library_note", None)
    if note:
        st.success(note + " Pulsa **📥 Cargar datos** o **Entrenar**.")

    st.write("Cada carrera real se descarga y se procesa **una sola vez**. Queda guardada aquí, y "
             "cualquier entrenamiento posterior la reutiliza en segundos, con cualquier ajuste "
             "(pilotos, vueltas mínimas, modo de evaluación…), **sin internet ni cuenta de "
             "F1 TV**.")
    if not rows:
        empty("🏎️", "Todavía no hay carreras descargadas",
              "Elige <b>F1 real (FastF1)</b> en la barra lateral y carga unas carreras: la "
              "primera vez tardan unos minutos y desde entonces aparecen aquí.")
        st.caption(f"Carpeta de la caché: `{root}`")
        return

    ready = [r for r in rows if r["status"] == "ready" and not race_library.has_problem(r)]
    problems = [r for r in rows if race_library.has_problem(r)]
    m = st.columns(4)
    kpi(m[0], "Sesiones listas", len(ready))
    kpi(m[1], "Sin procesar", sum(r["status"] == "raw" and not r.get("error") for r in rows),
        help="Descargadas por FastF1 pero aún sin procesar: la primera vez que se usen se "
             "procesa su telemetría, sin volver a descargarla.")
    kpi(m[2], "Con problemas", len(problems),
        help="Descargas incompletas (se cortaron), sesiones cuyo último intento dio error, o "
             "procesadas con telemetría en menos del "
             f"{race_library.MIN_TELEMETRY_COVERAGE:.0%} de las vueltas.")
    kpi(m[3], "Espacio en disco", human_size(sum(r["size"] for r in rows)))

    years = sorted({r["year"] for r in rows}, reverse=True)
    c1, c2, c3 = st.columns([1, 1, 2])
    season = c1.selectbox("Temporada", ["Todas", *years], key="library_year")
    only_bad = c2.toggle("Solo con problemas", key="library_bad", disabled=not problems)
    shown = [r for r in rows if (season == "Todas" or r["year"] == season)
             and (not only_bad or race_library.has_problem(r))]

    table = pd.DataFrame([{
        "Temporada": r["year"],
        "Carrera": r["gp"],
        "Sesión": r["session"],
        "Evento": r.get("event_name") or "",
        "Fecha": r.get("date") or "",
        "Vueltas limpias": "—" if r.get("laps") is None else str(r["laps"]),
        "Pilotos": "—" if r.get("drivers") is None else (
            f"{r['processed']} de {r['drivers']}" if race_library.is_partial(r)
            else str(r["drivers"])),
        "Estado": _state(r),
        "Tamaño": human_size(r["size"]),
    } for r in shown])
    c3.caption("Selecciona filas (casilla de la izquierda) para usarlas, completarlas, "
               "descargarlas de nuevo o borrarlas.")
    event = st.dataframe(
        table, hide_index=True, width="stretch", key=f"library_table_{ss.get('library_gen', 0)}",
        on_select="rerun", selection_mode="multi-row",
        column_config={
            "Temporada": st.column_config.NumberColumn(format="%d"),
            "Estado": st.column_config.TextColumn(width="large"),
        },
    )
    picked = [shown[i] for i in event.selection.rows if i < len(shown)]
    finish, redo = _to_finish(picked), _to_redo(picked)

    c1, c2, c3, c4 = st.columns([3, 3, 3, 2])
    c1.button(
        f"🏁 Usar {len(picked)} para entrenar" if picked else "🏁 Usar para entrenar",
        type="primary", disabled=not picked or busy(), width="stretch",
        on_click=_use, args=(picked,),
        help="Pone estas carreras y su temporada en la barra lateral.",
    )
    c2.button(
        f"⬇️ Terminar de descargar ({len(finish)})" if finish else "⬇️ Terminar de descargar",
        disabled=not finish or busy(), width="stretch", on_click=_fetch, args=(finish, False),
        help="Para las descargas que se cortaron o sin procesar: se conserva lo que ya está "
             "en disco, se descarga solo lo que falta y se procesa. En las listas solo para "
             "algunos pilotos, procesa los demás sin descargar nada. Las ✅ completas no se tocan.",
    )
    with c3.popover(
        f"🔄 Volver a descargar de cero ({len(redo)})" if redo else "🔄 Volver a descargar de cero",
        disabled=not redo or busy(), width="stretch",
    ):
        names = ", ".join(f"{r['gp']} {r['session']} {r['year']}" for r in redo)
        st.write(f"Se descargan **desde cero**, ignorando lo que haya en disco: {names}.")
        if len(redo) < len(picked):
            st.caption(f"Las otras {len(picked) - len(redo)} seleccionadas no tienen problemas "
                       "y no se tocan.")
        st.button("Sí, descargar de nuevo", type="primary", on_click=_fetch, args=(redo, True))
    with c4.popover("🗑️ Borrar", disabled=not picked or busy(), width="stretch"):
        st.write(f"¿Borrar {len(picked)} sesiones del disco? Para volver a usarlas habrá que "
                 "descargarlas de nuevo, con la cuenta de F1 TV.")
        st.button("Sí, borrar", type="primary", on_click=_delete, args=(picked,))

    account = f1account.status()
    from_env = bool(os.environ.get("F1_USERNAME") and os.environ.get("F1_PASSWORD"))
    if (finish or redo) and not account.signed_in and not from_env:
        st.caption("⚠️ Descargar necesita la cuenta de F1 TV: inicia sesión en la barra lateral "
                   "(«F1 real (FastF1)» con «Solo carreras ya descargadas» desactivado).")

    st.caption(
        f"Carpeta de la caché: `{root}`. Para guardarla en otro disco o compartirla entre "
        f"copias del proyecto, define la variable de entorno `{race_library.ENV_VAR}` con otra "
        "carpeta; para llevarla a otro ordenador, copia la carpeta entera. Desde la terminal: "
        "`python -m tirepinn.race_library` la lista."
    )
