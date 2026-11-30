"""The sidebar: every setting of a run, collected into a `Settings`."""

from __future__ import annotations

import os

import glossary
import streamlit as st
from job import Settings
from session import ss

from tirepinn import f1account, race_library
from tirepinn.config import CONTEXT_NAMES, LEARNABLE_PARAMS, REAL_DATA_FREE_PARAMS

PRESETS = {
    "Rápido (prueba, 1-3 min)": dict(adam=1200, lbfgs=300, stints=16, lstm=200),
    "Estándar (igual que el CLI)": dict(adam=15000, lbfgs=3000, stints=64, lstm=800),
}
CIRCUITS = [
    "Bahrain", "Saudi Arabia", "Australia", "Japan", "China", "Miami", "Imola", "Monaco",
    "Canada", "Spain", "Madrid", "Barcelona", "Austria", "Great Britain", "Hungary", "Belgium", "Netherlands",
    "Monza", "Azerbaijan", "Singapore", "Austin", "Mexico", "Brazil", "Las Vegas", "Qatar",
    "Abu Dhabi",
]


def _apply_preset() -> None:
    preset = PRESETS.get(ss.preset)
    if preset:
        ss.adam, ss.lbfgs, ss.stints, ss.lstm = (
            preset["adam"], preset["lbfgs"], preset["stints"], preset["lstm"]
        )


def _step(sb, n: int, title: str, hint: str) -> None:
    """A numbered step header, styled by ui.STYLE (.step)."""
    sb.markdown(f'<div class="step"><span class="n">{n}</span><div><div class="t">{title}</div>'
                f'<div class="h">{hint}</div></div></div>', unsafe_allow_html=True)


def _f1_account(sb) -> None:
    """Sign in to F1 TV from the sidebar. Only FastF1's temporary token is kept."""
    state = f1account.status()
    from_env = bool(os.environ.get("F1_USERNAME") and os.environ.get("F1_PASSWORD"))
    title = "🔑 Cuenta de F1 TV · " + ("sesión iniciada" if state.signed_in else (
        "desde variables de entorno" if from_env else "sin sesión"))
    with sb.expander(title, expanded=False):
        if state.problem:
            st.warning(state.problem)
            return
        if state.signed_in:
            st.success(f"Sesión iniciada hasta el {state.expires_text()}.")
            if st.button("Cerrar sesión", width="stretch"):
                f1account.sign_out()
                st.rerun()
            return
        st.caption(
            "La F1 solo entrega sus datos de tiempos a una cuenta con **F1 TV** activo. La "
            "contraseña se usa una vez para pedir un permiso temporal y no se guarda. Las "
            "carreras ya descargadas (🗄️ Archivo → Carreras descargadas) cargan sin cuenta."
        )
        if from_env:
            st.caption("`F1_USERNAME` y `F1_PASSWORD` están definidas: FastF1 las usará al "
                       "descargar aunque no inicies sesión aquí.")
        with st.form("f1-login", clear_on_submit=True, border=False):
            user = st.text_input("Correo", autocomplete="username")
            password = st.text_input("Contraseña", type="password",
                                     autocomplete="current-password")
            if st.form_submit_button("Iniciar sesión", type="primary"):
                try:
                    with st.spinner("Iniciando sesión en F1…"):
                        f1account.sign_in(user, password)
                except RuntimeError as exc:
                    st.error(f"No se pudo iniciar sesión: {exc}")
                else:
                    st.rerun()


def _downloaded_races(sb, year: int) -> tuple[str, ...]:
    """The race picker limited to what is on disk for `year`."""
    options = race_library.downloaded_races(race_library.cache_root(), year)
    if not options:
        sb.warning(f"No hay carreras de {year} descargadas. Cambia de temporada o desactiva "
                   "«Solo carreras ya descargadas» para descargar alguna.")
        return ()
    # Drop what is not on disk before the widget is drawn: it only accepts its options.
    ss.gps = [gp for gp in ss.gps if gp in options]
    chosen = tuple(sb.multiselect(
        f"Carreras descargadas de {year} ({len(options)})", options, key="gps",
        help="Solo aparecen las carreras de esta temporada que ya están en disco.",
    ))
    sb.button("Elegir todas las descargadas", width="stretch",
              on_click=lambda: ss.update(gps=list(options)))
    return chosen


def _library_status(sb, s: Settings) -> None:
    """Which chosen races are already on disk, and so load without downloading."""
    if not s.gps:
        return
    root = race_library.cache_root()

    def state(gp: str) -> str | None:
        """The worst availability over the sessions this run needs."""
        if s.split_mode != "practice":
            return race_library.availability(root, s.year, gp, s.session)
        race = race_library.availability(root, s.year, gp, "R")
        # Sprint weekends have FP1 only: one practice session is enough.
        practice = [race_library.availability(root, s.year, gp, x) for x in s.practice_sessions]
        best = "ready" if "ready" in practice else "raw" if "raw" in practice else None
        if race is None or best is None:
            return None
        return "ready" if race == best == "ready" else "raw"

    groups: dict[str | None, list[str]] = {}
    for gp in s.gps:
        groups.setdefault(state(gp), []).append(gp)
    missing = ("⏭ **No descargadas, se omiten**" if s.offline_only
               else "⬇️ **Se descargan la primera vez**")
    labels = {
        "ready": "📚 **Ya descargadas** (cargan en segundos, sin cuenta)",
        "raw": "📦 **Descargadas, sin procesar** (se procesan una vez, sin descargar)",
        None: missing + (f" (sin la sesión {s.session})" if s.offline_only
                         and s.split_mode != "practice" else ""),
    }
    parts = [f"{labels[k]}: {', '.join(v)}" for k, v in groups.items()]
    sb.caption("  \n".join(parts) + "  \nVer **🗄️ Archivo → Carreras descargadas**.")


def render() -> Settings:
    st.sidebar.markdown(
        '<div class="brand"><div class="bar"></div><div><div class="name">🏎️ F1 Tire PINN</div>'
        '<div class="sub">física + datos</div></div></div>',
        unsafe_allow_html=True,
    )

    sb = st.sidebar.container(border=True)
    _step(sb, 1, "Datos", "qué carreras y cómo evaluar")
    for key, value in (("source", "synthetic"), ("year", 2023), ("gps", ["Monza"]),
                       ("session_code", "R"), ("offline_only", False)):
        ss.setdefault(key, value)
    source = sb.radio(
        "Fuente", ["synthetic", "fastf1"], horizontal=True, key="source",
        format_func=lambda s: "Sintético (con verdad)" if s == "synthetic" else "F1 real (FastF1)",
    )
    s = Settings(source=source)
    if source == "synthetic":
        ss.setdefault("stints", 64)
        s.n_stints = sb.number_input("Número de stints", 8, 400, key="stints", step=8)
        s.noise_delta_s = sb.number_input("Ruido en el tiempo de vuelta [s]", 0.0, 1.0, 0.06, 0.01)
    else:
        s.offline_only = sb.toggle(
            "Solo carreras ya descargadas", key="offline_only",
            help="**Activado:** se entrena solo con lo que ya está en disco (🗄️ Archivo → "
                 "Carreras descargadas). No se usa internet ni la cuenta de F1 TV, y una carrera "
                 "que no esté descargada se omite.\n\n**Desactivado:** puedes elegir cualquier "
                 "carrera; las que falten se descargan (requiere F1 TV).",
        )
        if not s.offline_only:
            _f1_account(sb)
        s.year = int(sb.number_input("Temporada", 2018, 2030, key="year"))
        if s.offline_only:
            s.gps = _downloaded_races(sb, s.year)
        else:
            # Races picked in the library may carry FastF1's own name ("Italian Grand Prix").
            options = CIRCUITS + [gp for gp in ss.gps if gp not in CIRCUITS]
            s.gps = tuple(sb.multiselect(
                "Carreras", options, key="gps", accept_new_options=True,
                help="Con varias carreras el contexto varía de verdad; con una sola, el modelo "
                     "apenas ve algo más que el efecto del compuesto.",
            ))
        s.split_mode = sb.radio(
            "Cómo evaluar", ["random", "race", "practice"],
            format_func=lambda m: {"random": "Stints al azar",
                                   "race": "Una carrera fuera",
                                   "practice": "Prácticas → carrera"}[m],
            help="**Stints al azar**: se aparta una fracción de stints de las sesiones elegidas; "
                 "los de prueba son de las mismas carreras que los de entrenamiento.\n\n"
                 "**Una carrera fuera**: se entrena con todas las carreras menos una y se predice "
                 "esa, que el modelo nunca vio. Es la prueba de un circuito nuevo.\n\n"
                 "**Prácticas → carrera**: se entrena solo con las prácticas y se predice la "
                 "carrera del mismo fin de semana, dándole solo el compuesto, la duración de cada "
                 "stint y la temperatura de pista. La telemetría de carrera no se usa.",
        )
        if s.split_mode == "race":
            if len(s.gps) < 2:
                sb.warning("Elige al menos dos carreras: una para predecir y el resto para entrenar.")
            else:
                s.test_gp = sb.selectbox(
                    "Carrera que se predice", s.gps, index=len(s.gps) - 1,
                    help="Ningún stint de esta carrera se usa para entrenar: el modelo se "
                         "entrena con las demás y se mide aquí.",
                )
        if s.split_mode == "practice":
            s.practice_sessions = tuple(sb.multiselect(
                "Prácticas para entrenar", ["FP1", "FP2", "FP3"], default=["FP1", "FP2", "FP3"],
                help="Por defecto se descargan todas las prácticas del fin de semana. FP2 suele "
                     "tener las tandas largas con más combustible, las más parecidas a la "
                     "carrera. En fines de semana sprint solo hay FP1: las que falten se saltan.",
            )) or ("FP1", "FP2", "FP3")
            s.practice_fresh_only = not sb.toggle(
                "Usar juegos ya usados en prácticas", value=True,
                help="Los equipos reparten cada juego en varias tandas: en prácticas casi todas "
                     "son con neumáticos usados. Si se desactiva, solo quedan las primeras "
                     "tandas de cada juego y puede no quedar ninguna. El precio: esas tandas "
                     "empiezan con algo de desgaste, y el modelo supone d = 0 al inicio.",
            )
        else:
            s.session = sb.selectbox("Sesión", ["R", "S", "FP1", "FP2", "FP3", "Q"],
                                     key="session_code")
        _library_status(sb, s)
        adv = sb.expander("Opciones avanzadas de datos")
        drivers = adv.text_input("Pilotos (vacío = todos)", placeholder="VER HAM LEC")
        s.drivers = tuple(d.upper() for d in drivers.split())
        if s.drivers:
            adv.caption(
                "Se entrena solo con estos pilotos. El efecto del combustible y de la pista se "
                "mide igualmente con todos: necesita comparar coches."
            )
        s.aggregate_context = tuple(adv.multiselect(
            "Colapsar a la mediana de la carrera", CONTEXT_NAMES, default=["q_fric", "load"],
            help="Estos proxies varían mucho dentro de un mismo circuito sin predecir nada: "
                 "es ruido de medida. Ver dataset.aggregate_context_by_race.",
        ))
        s.min_stint_laps = int(adv.number_input(
            "Vueltas mínimas por stint", 4, 30, 6 if s.split_mode == "practice" else 8,
            help="Las tandas de práctica son cortas: con 8 vueltas mínimas se pierden muchas.",
        ))
        s.free_params = tuple(adv.multiselect(
            "Parámetros físicos a estimar", LEARNABLE_PARAMS, default=list(REAL_DATA_FREE_PARAMS),
            format_func=glossary.label,
            help="El resto se fija en los valores calibrados en el banco sintético. Con datos "
                 "reales solo k_w y κ son identificables.\n\n"
                 + glossary.help_text(LEARNABLE_PARAMS),
        ))
    if s.source == "synthetic" or s.split_mode == "random":
        s.test_fraction = sb.slider("Fracción de stints de prueba", 0.1, 0.5, 0.25, 0.05)
    s.seed = int(sb.number_input("Semilla", 0, 10_000, 42))

    sb = st.sidebar.container(border=True)
    _step(sb, 2, "Entrenamiento", "cuánto entrena la red")
    ss.setdefault("adam", 15000)
    ss.setdefault("lbfgs", 3000)
    ss.setdefault("lstm", 800)
    sb.selectbox("Preajuste", [*PRESETS, "Personalizado"], index=1, key="preset",
                 on_change=_apply_preset)
    s.adam_iters = int(sb.number_input("Iteraciones Adam", 0, 200_000, key="adam", step=500))
    s.lbfgs_iters = int(sb.number_input("Iteraciones L-BFGS", 0, 50_000, key="lbfgs", step=250))
    s.train_baselines = sb.checkbox("Entrenar también las líneas base (lineal y LSTM)", True)
    if s.train_baselines:
        s.lstm_epochs = int(sb.number_input("Épocas LSTM", 10, 10_000, key="lstm", step=50))

    with sb.expander("Avanzado: red, pérdida y carpeta"):
        s.lr = float(st.number_input("Tasa de aprendizaje", 1e-5, 1e-1, 1e-3, format="%.0e"))
        s.hidden_width = int(st.number_input("Neuronas por capa", 8, 512, 64, 8))
        s.hidden_depth = int(st.number_input("Capas ocultas", 1, 10, 4))
        s.activation = st.selectbox(
            "Función de activación", ["tanh", "sin", "swish", "gelu"],
            help="Debe ser suave: el residuo físico deriva la red. Por eso no se ofrece ReLU, "
                 "cuya segunda derivada es cero. La forma de la curva de desgaste la fijan las "
                 "ecuaciones, no la activación.",
        )
        s.num_domain = int(st.number_input("Puntos de colocación", 200, 50_000, 4000, 200))
        s.display_every = int(st.number_input(
            "Refrescar pérdida cada N iteraciones", 10, 5000, 100, 10,
            help="Cada cuántas iteraciones se anota la pérdida y se dibuja un punto. Más bajo: "
                 "curvas más finas desde el principio, a cambio de un poco de tiempo.",
        ))
        default_w = 20.0 if source == "synthetic" else 5.0
        s.w_data_delta = float(st.number_input(
            "Peso del término de datos (ritmo)", 0.1, 500.0, default_w, 0.5,
            help="20 en sintético, 5 con datos reales: el ruido de una vuelta real es ~10x mayor.",
        ))
        s.out_dir = st.text_input("Carpeta de resultados", "outputs/gui",
                                  help="Cada entrenamiento se guarda en una carpeta nueva dentro.")
    return s
