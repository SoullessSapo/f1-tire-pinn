"""🏎️ Carreras descargadas: the race library every training reuses.

Each session is downloaded and processed once (see tirepinn.race_library);
from then on it loads in seconds with any setting, offline and without an F1
TV account. This view lists what is on disk, sends a selection to the sidebar
to train on it, and deletes what is no longer needed.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st
from session import busy, ss
from ui import empty, kpi

from tirepinn import race_library
from tirepinn.race_library import human_size

SESSIONS = ("R", "S", "FP1", "FP2", "FP3", "Q")  # the sidebar's session choices
STATUS = {
    "ready": "✅ Lista",
    "raw": "📦 Solo descargada",
}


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


def _delete(rows: list[dict]) -> None:
    root = _root()
    for r in rows:
        if r["status"] == "ready":
            race_library.delete(r["path"], root)
        else:
            race_library.delete_raw(r["path"], root)
    ss.library_note = f"Borradas {len(rows)} sesiones del disco."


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

    ready = [r for r in rows if r["status"] == "ready"]
    m = st.columns(4)
    kpi(m[0], "Sesiones listas", len(ready))
    kpi(m[1], "Solo descargadas", len(rows) - len(ready),
        help="Están en la caché de FastF1 pero aún no se procesaron: la primera vez que se usen "
             "se procesa su telemetría (minutos), sin volver a descargarla.")
    kpi(m[2], "Temporadas", len({r["year"] for r in rows}))
    kpi(m[3], "Espacio en disco", human_size(sum(r["size"] for r in rows)))

    years = sorted({r["year"] for r in rows}, reverse=True)
    c1, c2 = st.columns([1, 3])
    season = c1.selectbox("Temporada", ["Todas", *years], key="library_year")
    shown = [r for r in rows if season == "Todas" or r["year"] == season]

    table = pd.DataFrame([{
        "Temporada": r["year"],
        "Carrera": r["gp"],
        "Sesión": r["session"],
        "Evento": r.get("event_name") or "",
        "Fecha": r.get("date") or "",
        "Vueltas limpias": "—" if r.get("laps") is None else str(r["laps"]),
        "Pilotos": "—" if r.get("drivers") is None else str(r["drivers"]),
        "Estado": STATUS[r["status"]],
        "Tamaño": human_size(r["size"]),
    } for r in shown])
    c2.caption("Selecciona filas (casilla de la izquierda) para usarlas o borrarlas. "
               "✅ **Lista**: carga en segundos. 📦 **Solo descargada**: se procesa una vez, "
               "sin descargar.")
    event = st.dataframe(
        table, hide_index=True, width="stretch", key="library_table",
        on_select="rerun", selection_mode="multi-row",
        column_config={
            "Temporada": st.column_config.NumberColumn(format="%d"),
        },
    )
    picked = [shown[i] for i in event.selection.rows if i < len(shown)]

    c1, c2, _ = st.columns([2, 1, 2])
    c1.button(
        f"🏁 Usar {len(picked)} para entrenar" if picked else "🏁 Usar para entrenar",
        type="primary", disabled=not picked or busy(), width="stretch",
        on_click=_use, args=(picked,),
        help="Pone estas carreras y su temporada en la barra lateral.",
    )
    with c2.popover("🗑️ Borrar", disabled=not picked or busy(), width="stretch"):
        st.write(f"¿Borrar {len(picked)} sesiones del disco? Para volver a usarlas habrá que "
                 "descargarlas de nuevo, con la cuenta de F1 TV.")
        st.button("Sí, borrar", type="primary", on_click=_delete, args=(picked,))

    st.caption(
        f"Carpeta de la caché: `{root}`. Para guardarla en otro disco o compartirla entre "
        f"copias del proyecto, define la variable de entorno `{race_library.ENV_VAR}` con otra "
        "carpeta; para llevarla a otro ordenador, copia la carpeta entera. Desde la terminal: "
        "`python -m tirepinn.race_library` la lista."
    )
