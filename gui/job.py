"""Background work for the GUI: data loading and the full training pipeline.

Streamlit reruns its script on every interaction, so anything that takes longer
than a click -- downloading a season from FastF1, training the PINN -- runs in a
worker thread. The thread never touches Streamlit; it only writes into a `Job`
object that the interface polls and draws once a second.

The pipeline is the one in `run_train.py`, reused function for function, so a
model trained from the interface is the same model the command line would give.
"""

from __future__ import annotations

import argparse
import io
import threading
import time
import traceback
from contextlib import redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import run_train
import torch

from tirepinn.baselines import LinearDegBaseline, LSTMBaseline
from tirepinn.config import REAL_DATA_FREE_PARAMS, Config
from tirepinn.data_fastf1 import LoadCancelled, LoadProgress
from tirepinn.dataset import StintDataset, aggregate_context_by_race, race_codes
from tirepinn.evaluate import evaluate, format_report, parameter_recovery
from tirepinn.physics import GROUND_TRUTH
from tirepinn.pinn import TirePINN, dde  # pinn selects the backend before importing deepxde

LOSS_LABELS = ["EDO térmica", "EDO desgaste", "Cota d ≤ d_max", "Datos: ritmo", "Datos: temperatura"]


@dataclass
class Settings:
    """Everything the sidebar collects. Mirrors the options of `run_train.py`."""

    source: str = "synthetic"
    seed: int = 42
    out_dir: str = "outputs/gui"
    test_fraction: float = 0.25

    # synthetic
    n_stints: int = 64
    noise_delta_s: float = 0.06

    # fastf1
    year: int = 2023
    gps: tuple[str, ...] = ("Monza",)
    session: str = "R"
    drivers: tuple[str, ...] = ()
    offline_only: bool = False  # only races already on disk, nothing downloaded
    aggregate_context: tuple[str, ...] = ("q_fric", "load")
    free_params: tuple[str, ...] = REAL_DATA_FREE_PARAMS
    min_stint_laps: int = 8
    # "random": hold out a random fraction of stints. "practice": train on the
    # practice sessions below and test on the race of the same weekends.
    # "race": train on every race but `test_gp` and test on that one.
    split_mode: str = "random"
    test_gp: str = ""
    practice_sessions: tuple[str, ...] = ("FP1", "FP2", "FP3")
    practice_fresh_only: bool = False

    # training
    adam_iters: int = 15000
    lbfgs_iters: int = 3000
    lr: float = 1e-3
    hidden_width: int = 64
    hidden_depth: int = 4
    activation: str = "tanh"
    display_every: int = 100
    num_domain: int = 4000
    w_data_delta: float | None = None  # None = the default for the source
    train_baselines: bool = True
    lstm_epochs: int = 800

    def data_key(self) -> tuple:
        """Identity of the dataset these settings produce, to reuse it between runs."""
        if self.source == "synthetic":
            return ("synthetic", self.n_stints, self.noise_delta_s, self.seed)
        return (
            "fastf1", self.year, self.gps, self.session, self.drivers, self.aggregate_context,
            # The held-out race is chosen after loading: "random" and "race" share the data.
            self.min_stint_laps, "practice" if self.practice_to_race else "races",
            self.offline_only,
            self.practice_sessions, self.practice_fresh_only,
        )

    @property
    def practice_to_race(self) -> bool:
        return self.source == "fastf1" and self.split_mode == "practice"

    @property
    def race_held_out(self) -> bool:
        return self.source == "fastf1" and self.split_mode == "race"

    def as_args(self) -> argparse.Namespace:
        """The same namespace `run_train.parse_args()` would produce."""
        return argparse.Namespace(
            source=self.source,
            out=self.out_dir,
            seed=self.seed,
            quick=False,
            stints=self.n_stints,
            year=self.year,
            gp=list(self.gps) or ["Monza"],
            session=self.session,
            drivers=list(self.drivers),
            offline=self.offline_only,
            adam=self.adam_iters,
            lbfgs=self.lbfgs_iters,
            lstm_epochs=self.lstm_epochs,
            no_baselines=not self.train_baselines,
            aggregate_context=list(self.aggregate_context),
            free_params=list(self.free_params) or None,
        )

    def to_config(self) -> Config:
        """`run_train.build_config`, plus the extra knobs only the GUI exposes."""
        cfg = run_train.build_config(self.as_args())
        cfg.data.noise_delta_s = self.noise_delta_s
        cfg.data.test_fraction = self.test_fraction
        cfg.pinn.lr = self.lr
        cfg.pinn.hidden = tuple([self.hidden_width] * self.hidden_depth)
        cfg.pinn.activation = self.activation
        cfg.pinn.display_every = self.display_every
        cfg.pinn.num_domain = self.num_domain
        cfg.data.min_stint_laps = self.min_stint_laps
        if self.practice_to_race:
            cfg.data.session = "R"
            cfg.data.train_sessions = tuple(self.practice_sessions)
        if self.race_held_out:
            cfg.data.test_gp = self.test_gp
        if self.w_data_delta is not None:
            cfg.pinn.w_data_delta = self.w_data_delta
        return cfg


@dataclass
class Result:
    """Everything a finished training run leaves behind for the results tabs."""

    cfg: Config
    data: object
    train: object
    test: object
    models: dict
    metrics: list         # on the test stints
    train_metrics: list   # on the training stints, to compare against
    report: str
    recovery: list | None
    out_dir: Path
    seconds: float


class _PINNProgress(dde.callbacks.Callback):
    """Copies DeepXDE's loss history and the physical parameters into the job."""

    def __init__(self, job: Job, pinn: TirePINN):
        super().__init__()
        self.job = job
        self.pinn = pinn
        self.seen = 0

    def on_train_begin(self):
        # `TirePINN.train` calls `model.train` twice: Adam first, then L-BFGS.
        if isinstance(self.model.opt, torch.optim.LBFGS):
            s = self.job.settings
            self.job.lbfgs_start = int(self.model.train_state.step)
            self.job._set_stage(
                f"Afinando la PINN con L-BFGS ({s.lbfgs_iters:,} iteraciones tras {s.adam_iters:,} de Adam)",
                self.job.progress,
            )

    def on_epoch_end(self):
        job = self.job
        job.iteration = int(self.model.train_state.step)
        if job.stop_requested.is_set():
            self.model.stop_training = True
            # Skip the L-BFGS phase too if Adam is the one being stopped.
            self.pinn.cfg.pinn.lbfgs_iters = 0

        history = self.model.losshistory
        if len(history.steps) == self.seen:
            return
        params = self.pinn.learned_params().as_dict()
        phase = job.phase
        new = list(zip(history.steps[self.seen :], history.loss_train[self.seen :], strict=False))
        for k, (step, loss) in enumerate(new):
            terms = [float(v) for v in loss]
            # Parameters can only be read now, i.e. at the newest record. Older
            # records in the same batch -- such as the L-BFGS starting point, logged
            # before its first chunk ran -- keep the last values actually seen.
            last = k == len(new) - 1 or not job.param_trace
            job.loss_steps.append(int(step))
            job.loss_terms.append(terms)
            job.param_trace.append((int(step), params if last else job.param_trace[-1][1]))
            job.loss_phases.append(phase)
            job.log(
                f"{phase:<6} iter {job.phase_step(int(step)):>6d} | pérdida total {sum(terms):.4e} | "
                + " ".join(f"L{i + 1}={v:.2e}" for i, v in enumerate(terms))
            )
        self.seen = len(history.steps)


# FastF1's log lines, in the words the interface uses.
_FASTF1_WORDS = (
    ("Using cached data", "leyendo la caché de FastF1"),
    ("Fetching season schedule", "pidiendo el calendario"),
    ("session info", "pidiendo los datos de la sesión"),
    ("driver list", "pidiendo la lista de pilotos"),
    ("Fetching timing app data", "descargando los neumáticos de cada vuelta"),
    ("Fetching timing data", "descargando los tiempos de vuelta"),
    ("Parsing timing data", "leyendo los tiempos de vuelta"),
    ("Processing timing data", "procesando los tiempos de vuelta"),
    ("track status", "descargando el estado de la pista"),
    ("session status", "descargando el estado de la sesión"),
    ("race control", "descargando los mensajes de dirección de carrera"),
    ("lap count", "descargando el contador de vueltas"),
    ("Fetching car data", "descargando la telemetría de los coches (lo más lento)"),
    ("Parsing car data", "leyendo la telemetría de los coches"),
    ("Fetching position data", "descargando las posiciones GPS"),
    ("Parsing position data", "leyendo las posiciones GPS"),
    ("weather", "descargando el tiempo atmosférico"),
    ("Finished loading", "descarga completa"),
)


class _LiveLog(io.TextIOBase):
    """A stdout that hands each finished line to the job's log at once."""

    def __init__(self, job: Job):
        self.job = job
        self.pending = ""

    def write(self, text: str) -> int:
        self.pending += text
        *lines, self.pending = self.pending.split("\n")
        for line in lines:
            if line.strip():
                self.job.log(line)
        return len(text)

    def flush(self) -> None:
        if self.pending.strip():
            self.job.log(self.pending)
        self.pending = ""


class _DataProgress(LoadProgress):
    """Turns the loader's race-by-race reports into the job's bar, stage and table."""

    def __init__(self, job: Job, plan: list[tuple[str, str]]):
        """`plan`: every (race, session) to load, in the order the loader takes them."""
        self.job = job
        self.total = max(len(plan), 1)
        self.done = 0
        self.row: dict | None = None
        self.started = time.time()
        job.races = [{"Carrera": gp, "Sesión": session, "Estado": "🕓 en cola",
                      "Stints": "—", "Tiempo": ""} for gp, session in plan]

    def race_start(self, gp, session, index, total):
        queued = [r for r in self.job.races if (r["Carrera"], r["Sesión"]) == (gp, session)
                  and r["Estado"].startswith("🕓")]
        if queued:
            self.row = queued[0]
        else:
            self.row = {"Carrera": gp, "Sesión": session, "Stints": "—", "Tiempo": ""}
            self.job.races.append(self.row)
        self.row["Estado"] = "⏳ empezando"
        self.started = time.time()
        self._show(0.0, "empezando")

    def step(self, key, fraction, **info):
        if self.job.stop_requested.is_set():
            raise LoadCancelled()
        if key == "library":
            text = "leída de la biblioteca, sin descargar"
        elif key == "download":
            text = "conectando con la F1 (FastF1)"
        elif key == "fastf1":
            detail = info.get("detail", "")
            text = next((es for en, es in _FASTF1_WORDS if en.lower() in detail.lower()), None)
            if text is None:
                return
        elif key == "telemetry":
            text = (f"procesando la telemetría: {info['k']}/{info['n']} pilotos listos "
                    f"({info['driver']})")
        elif key == "save":
            text = "guardando en la biblioteca"
        else:
            text = key
        self._show(fraction, text)

    def race_done(self, gp, session, n_stints, origin, seconds):
        state = "📚 de la biblioteca" if origin == "library" else "✅ descargada y guardada"
        self._finish(state, n_stints, seconds)
        self.job.log(f"{state}: {gp} {session} · {n_stints} stints · {seconds:.0f} s")

    def race_duplicate(self, gp, session, same_as):
        self._finish(f"⏭ repetida: es la misma carrera que {same_as}", None, 0.0)
        self.job.log(f"⏭ {gp} {session}: es la misma carrera que {same_as}, no se carga dos veces")

    def race_skipped(self, gp, session, reason):
        self._finish("⏭ no está descargada (o quedó incompleta): se omite", None, 0.0)
        self.job.log(f"⏭ {gp} {session}: no está descargada, se omite (solo carreras descargadas)")

    def race_failed(self, gp, session, error):
        short = error.splitlines()[0][:160] if error else "error"
        self._finish("❌ " + short, None, time.time() - self.started)
        self.job.log(f"❌ {gp} {session} falló: {error}")

    def _finish(self, state, n_stints, seconds):
        self.done += 1
        if self.row is not None:
            self.row.update({"Estado": state, "Stints": "—" if n_stints is None else n_stints,
                             "Tiempo": f"{seconds:.0f} s"})
        self.job.data_progress = min(self.done / self.total, 1.0)

    def _show(self, fraction, text):
        job = self.job
        job.data_progress = min((self.done + fraction) / self.total, 1.0)
        if self.row is not None:
            self.row["Estado"] = "⏳ " + text
            where = f"{self.row['Carrera']} {self.row['Sesión']}"
            job.stage = f"Datos {min(self.done + 1, self.total)}/{self.total} · {where}: {text}"


class Job(threading.Thread):
    """One unit of background work: `kind` is "data", "train" or "fetch".

    "fetch" downloads library sessions (`targets`) without loading them for
    training: to complete an interrupted download or redo one from scratch.
    """

    def __init__(self, kind: str, settings: Settings, cached_data=None,
                 targets: list[dict] | None = None):
        super().__init__(daemon=True)
        self.kind = kind
        self.settings = settings
        self.cached_data = cached_data  # (key, dataset) from an earlier load
        self.targets = targets or []  # "fetch": dicts with year, gp, session, force

        self.stage = "En cola"
        self.progress = 0.0
        self.started = time.time()
        self.finished: float | None = None
        self.lines: list[str] = []
        self.error: str | None = None
        self.stop_requested = threading.Event()

        # live training traces
        self.iteration = 0  # DeepXDE's global step, Adam and L-BFGS together
        self.train_started: float | None = None  # when the PINN's first iteration began
        self.total_iterations = settings.adam_iters + settings.lbfgs_iters
        self.lbfgs_start: int | None = None  # global step at which L-BFGS began
        self.loss_steps: list[int] = []
        self.loss_phases: list[str] = []  # "Adam" or "L-BFGS", one per loss record
        self.loss_terms: list[list[float]] = []
        self.param_trace: list[tuple[int, dict]] = []
        self.lstm_loss: list[float] = []
        self.free_params: tuple[str, ...] = ()

        # data loading, followed race by race (see _DataProgress)
        self.loading_data = False
        self.data_progress = 0.0
        self.races: list[dict] = []

        self.data = None
        self.result: Result | None = None
        self.out_dir: Path | None = None  # this run's own folder, once training starts
        self.harvested = False  # its output was moved into the session

    # ------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self.is_alive()

    @property
    def elapsed(self) -> float:
        return (self.finished or time.time()) - self.started

    @property
    def phase(self) -> str:
        return "Adam" if self.lbfgs_start is None else "L-BFGS"

    def phase_step(self, step: int) -> int:
        """Iterations into the current phase, counting each phase from zero."""
        return step if self.lbfgs_start is None else step - self.lbfgs_start

    def pace(self) -> tuple[float, float] | None:
        """(iterations per second, seconds left) of the PINN, once it has a few behind it.

        L-BFGS iterations cost a few function evaluations each, so the estimate
        made during Adam is a lower bound.
        """
        if self.train_started is None or self.iteration < 10:
            return None
        rate = self.iteration / max(time.time() - self.train_started, 1e-9)
        return rate, max(self.total_iterations - self.iteration, 0) / rate

    @property
    def adam_iteration(self) -> int:
        return self.iteration if self.lbfgs_start is None else self.lbfgs_start

    @property
    def lbfgs_iteration(self) -> int:
        return 0 if self.lbfgs_start is None else self.iteration - self.lbfgs_start

    def log(self, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        for line in str(message).rstrip().splitlines():
            self.lines.append(f"[{stamp}] {line}")

    def _set_stage(self, stage: str, progress: float) -> None:
        self.stage = stage
        self.progress = progress
        self.log(f"── {stage}")

    # ------------------------------------------------------------------
    def run(self) -> None:
        try:
            if self.kind == "data":
                self._load_data()
            elif self.kind == "fetch":
                self._fetch()
            else:
                self._train()
            self._set_stage("Detenido por el usuario" if self._stopped() else "Terminado", 1.0)
        except LoadCancelled:
            for row in self.races:
                if row["Estado"].startswith("⏳"):
                    row["Estado"] = "⏹ detenida (no se guardó)"
            done = sum(r["Estado"].startswith(("✅", "📚")) for r in self.races)
            self.stage = (f"Carga detenida: {done} de {len(self.races)} carreras terminadas, "
                          "ya guardadas en la biblioteca")
            self.log(self.stage)
        except Exception as exc:  # shown in the interface, not raised into the void
            self.error = f"{type(exc).__name__}: {exc}"
            self.log(traceback.format_exc())
            self.stage = "Error"
        finally:
            self.loading_data = False
            self.finished = time.time()

    def _stopped(self) -> bool:
        return self.stop_requested.is_set()

    def _load_data(self):
        s = self.settings
        key = s.data_key()
        if self.cached_data is not None and self.cached_data[0] == key:
            self.log("Reutilizando los datos ya cargados")
            self.data = self.cached_data[1]
            return self.data

        cfg = s.to_config()
        progress = None
        if s.source == "synthetic":
            self._set_stage("Generando datos sintéticos", 0.02)
        else:
            gps = list(s.gps) or ["Monza"]
            sessions = [*s.practice_sessions, "R"] if s.practice_to_race else [s.session]
            self._set_stage(f"Cargando FastF1 {s.year}: {', '.join(gps)} "
                            f"({len(gps) * len(sessions)} sesiones, una tras otra)", 0.02)
            self.data_progress = 0.0
            self.loading_data = True
            # The loader's order: each practice session over every race, then the races.
            progress = _DataProgress(self, [(gp, x) for x in sessions for gp in gps])
        out = _LiveLog(self)
        try:
            with redirect_stdout(out):
                if s.practice_to_race:
                    data = _practice_to_race_data(cfg, s, progress)
                else:
                    data = run_train.load_data(cfg, s.as_args(), progress)
        finally:
            out.flush()
            self.loading_data = False
        self.log(data.describe())
        self.data = data
        return data

    def _fetch(self) -> None:
        """Download each target, one after another, into the race library."""
        from tirepinn import data_fastf1
        from tirepinn.config import DataConfig

        plan = [(f"{t['gp']} {t['year']}", t["session"]) for t in self.targets]
        redo = sum(t["force"] for t in self.targets)
        self._set_stage(f"Descargando {len(plan)} sesiones"
                        + (f" ({redo} desde cero)" if redo else ""), 0.02)
        self.data_progress = 0.0
        self.loading_data = True
        progress = _DataProgress(self, plan)
        out = _LiveLog(self)
        for i, (t, (label, session)) in enumerate(zip(self.targets, plan, strict=True), 1):
            progress.race_start(label, session, i, len(plan))
            cfg = DataConfig(year=int(t["year"]), gp=t["gp"], session=session)
            started = time.time()
            try:
                with redirect_stdout(out):
                    record = data_fastf1.race_laps(cfg, progress, force=t["force"])
            except LoadCancelled:
                raise
            except Exception as exc:
                progress.race_failed(label, session, str(exc))
                continue
            finally:
                out.flush()
            try:  # stints with the default settings, as a sanity count
                n_stints = len(data_fastf1.dataset_from_laps(record, cfg).stints)
            except Exception:
                n_stints = 0
            progress.race_done(label, session, n_stints, "download", time.time() - started)
        self.loading_data = False

    def _train(self) -> None:
        import history  # imports this module, so only once it is loaded

        s = self.settings
        data = self._load_data()
        cfg = s.to_config()
        # Every run gets its own folder, so earlier runs stay in the history.
        out = history.run_folder(s.out_dir, s)
        cfg.out_dir = str(out)
        out.mkdir(parents=True, exist_ok=True)
        self.out_dir = out
        t0 = time.time()

        if "test_ids" in data.meta:  # practice -> race: the split is fixed by session
            test_ids = set(data.meta["test_ids"])
            train = StintDataset([x for x in data.stints if x.stint_id not in test_ids], data.source)
            test = StintDataset([x for x in data.stints if x.stint_id in test_ids], data.source)
            self.log(f"Prácticas -> carrera: {len(train)} stints de práctica / {len(test)} de carrera")
        elif s.race_held_out:
            train, test = split_by_race(data, s.gps, s.test_gp)
            self.log(f"Carrera fuera: {len(train)} stints de las otras carreras / "
                     f"{len(test)} de {s.test_gp}, que no se usa para entrenar")
        else:
            train, test = data.split(cfg.data.test_fraction, seed=s.seed)
            self.log(f"División por stint: {len(train)} entrenamiento / {len(test)} prueba")

        # ---- PINN
        self._set_stage("Construyendo la PINN", 0.05)
        pinn = TirePINN(cfg)
        pinn.build(train)
        self.free_params = tuple(pinn._raw_vars)
        self._set_stage(f"Entrenando la PINN con Adam ({cfg.pinn.adam_iters:,} iteraciones; luego L-BFGS {cfg.pinn.lbfgs_iters:,})", 0.08)
        from tirepinn.pinn import compute_device

        where = next(pinn.net.parameters()).device  # where the network really is
        self.log(f"Dispositivo de cálculo: {compute_device()[1]} · red en «{where}»")
        self.train_started = time.time()
        pinn.train(out, callbacks=[_PINNProgress(self, pinn)])
        models = {"PINN": pinn}

        # ---- baselines
        if s.train_baselines and not self._stopped():
            self._set_stage("Ajustando la regresión lineal", 0.80)
            models["Linear (classic)"] = LinearDegBaseline(cfg.physics).fit(train)

            self._set_stage(f"Entrenando la LSTM ({s.lstm_epochs} épocas)", 0.82)

            def on_epoch(epoch: int, loss: float) -> bool:
                self.lstm_loss.append(loss)
                self.progress = 0.82 + 0.08 * epoch / max(s.lstm_epochs, 1)
                return self._stopped()

            models["LSTM (black box)"] = LSTMBaseline(
                cfg.physics, epochs=s.lstm_epochs, seed=s.seed
            ).fit(train, on_epoch=on_epoch)

        # ---- evaluation, figures, persistence
        self._set_stage("Evaluando en stints no vistos", 0.91)
        metrics = [evaluate(name, m.predict_stint, test, cfg.physics) for name, m in models.items()]
        train_metrics = [
            evaluate(name, m.predict_stint, train, cfg.physics) for name, m in models.items()
        ]
        report = format_report(metrics)
        self.log(report)

        recovery = None
        recovery_txt = ""
        if cfg.data.source == "synthetic":
            recovery = parameter_recovery(pinn.learned_params(), GROUND_TRUTH, cfg.pinn.free_params)
            recovery_txt = run_train.parameter_recovery_table(pinn, cfg.pinn.free_params)
            self.log(recovery_txt)

        self._set_stage("Generando figuras y guardando el modelo", 0.95)
        run_train.save_figures(models, pinn, test, cfg, out)
        pinn.save(out)
        cfg.to_json(str(out / "config.json"))
        with open(out / "report.txt", "w", encoding="utf-8") as fh:
            fh.write(data.describe() + "\n\n" + report + "\n" + recovery_txt + "\n")
        self.log(f"Modelo, figuras e informe en {out.resolve()}")

        self.result = Result(
            cfg=cfg,
            data=data,
            train=train,
            test=test,
            models=models,
            metrics=metrics,
            train_metrics=train_metrics,
            report=report,
            recovery=recovery,
            out_dir=out,
            seconds=time.time() - t0,
        )
        try:
            history.save_run(self, self.result)
            self.log("Guardado en el historial: se puede reabrir desde 🗂️ Historial")
        except Exception as exc:  # the run itself is fine; only reopening it later is lost
            self.log(f"No se pudo guardar en el historial: {type(exc).__name__}: {exc}")


def split_by_race(data: StintDataset, gps, test_gp: str) -> tuple[StintDataset, StintDataset]:
    """Every stint of `test_gp` to the test set, the other races to training.

    Multi-race stint ids start with their race's code (see dataset.race_codes),
    which is what tells the races apart. A test race given under a second name
    of a race already in the list ("Bahrain Grand Prix" for "Bahrain") counts as
    that race.
    """
    if len(gps) < 2 or test_gp not in gps:
        raise RuntimeError("Para dejar una carrera fuera elige al menos dos carreras y cuál predecir.")
    codes = data.meta.get("codes") or race_codes(gps)
    test_gp = data.meta.get("aliases", {}).get(test_gp, test_gp)
    prefix = f"{codes[test_gp]}-"
    test = [x for x in data.stints if x.stint_id.startswith(prefix)]
    train = [x for x in data.stints if not x.stint_id.startswith(prefix)]
    if not test:
        raise RuntimeError(f"{test_gp} no dio stints válidos: elige otra carrera para predecir.")
    if not train:
        raise RuntimeError(f"Solo {test_gp} dio stints válidos: no queda nada para entrenar.")
    return (StintDataset(train, data.source, dict(data.meta, split="train")),
            StintDataset(test, data.source, dict(data.meta, split="test")))


def _practice_to_race_data(cfg: Config, s: Settings, progress=None) -> StintDataset:
    """Practice stints plus race stints in one set, with the race ids in `meta`.

    Context aggregation runs on each half separately: pooling a race's practice
    and race stints into one median would leak the race's track temperature
    into practice and the other way round.
    """
    from tirepinn import data_fastf1

    train, test = data_fastf1.build_practice_to_race(
        cfg.data, cfg.physics, s.gps, s.practice_sessions,
        practice_fresh_only=s.practice_fresh_only, progress=progress,
    )
    if s.aggregate_context:
        train = aggregate_context_by_race(train, s.aggregate_context)
        test = aggregate_context_by_race(test, s.aggregate_context)
    if test.meta.get("no_practice"):
        print(f"  Sin prácticas, se omiten en la prueba: {', '.join(test.meta['no_practice'])}")
    return StintDataset(
        train.stints + test.stints,
        f"{train.source} -> {test.source}",
        {"test_ids": [x.stint_id for x in test.stints], "sessions": list(s.practice_sessions)},
    )


def loss_labels(n_terms: int) -> list[str]:
    return LOSS_LABELS[:n_terms] + [f"L{i + 1}" for i in range(len(LOSS_LABELS), n_terms)]

