"""Train the degradation PINN and compare it against the baselines.

Examples
--------
    python run_train.py --source synthetic --stints 64
    python run_train.py --source synthetic --quick
    python run_train.py --source fastf1 --year 2023 --gp Monza Hungary
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np

from tirepinn import plots
from tirepinn.baselines import LinearDegBaseline, LSTMBaseline
from tirepinn.config import REAL_DATA_FREE_PARAMS, Config
from tirepinn.dataset import aggregate_context_by_race
from tirepinn.evaluate import evaluate, format_report, parameter_recovery
from tirepinn.physics import GROUND_TRUTH
from tirepinn.pinn import LEARNABLE, TirePINN


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--source", choices=["synthetic", "fastf1"], default="synthetic")
    p.add_argument("--out", default="outputs", help="output directory")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true", help="short run to validate the pipeline")

    g = p.add_argument_group("synthetic")
    g.add_argument("--stints", type=int, default=64)

    g = p.add_argument_group("fastf1")
    g.add_argument("--year", type=int, default=2023)
    g.add_argument(
        "--gp",
        nargs="+",
        default=["Monza"],
        help="one or more races. With several the context genuinely varies; "
        "with only one the model mostly sees the effect of compound alone.",
    )
    g.add_argument("--session", default="R")
    g.add_argument("--drivers", nargs="*", default=[], help="e.g. VER HAM LEC")
    g.add_argument(
        "--offline",
        action="store_true",
        help="use only races already downloaded (race library or FastF1 cache); "
        "the others are skipped instead of downloaded",
    )

    g = p.add_argument_group("training")
    g.add_argument("--adam", type=int, default=15000)
    g.add_argument("--lbfgs", type=int, default=3000)
    g.add_argument("--lstm-epochs", type=int, default=800)
    g.add_argument("--no-baselines", action="store_true")
    g.add_argument(
        "--aggregate-context",
        nargs="+",
        default=["q_fric", "load"],
        metavar="FIELD",
        help="collapse these context proxies to their per-race median. The "
        "default pair is measured, not guessed: their within-circuit variation "
        "predicts nothing. See dataset.aggregate_context_by_race.",
    )
    g.add_argument(
        "--no-aggregate-context",
        action="store_const",
        const=[],
        dest="aggregate_context",
        help="keep every context proxy at its per-stint value",
    )
    g.add_argument(
        "--free-params",
        nargs="+",
        default=None,
        help="physical parameters to estimate on real data. Defaults to "
        "config.REAL_DATA_FREE_PARAMS; more data allows freeing more of them.",
    )
    return p.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    """Translate the command line into a `Config`, applying the real-data defaults."""
    cfg = Config(out_dir=args.out)
    cfg.pinn.seed = args.seed
    cfg.pinn.adam_iters = 1200 if args.quick else args.adam
    cfg.pinn.lbfgs_iters = 300 if args.quick else args.lbfgs
    cfg.data.source = args.source
    cfg.data.n_stints = 16 if args.quick else args.stints
    cfg.data.year = args.year
    cfg.data.gp = args.gp[0]
    cfg.data.gps = tuple(args.gp)
    cfg.data.session = args.session
    cfg.data.drivers = tuple(args.drivers)
    cfg.data.offline_only = bool(getattr(args, "offline", False))
    # Temperature is not observable in real data: only the synthetic bench can
    # give the network a thermal reference.
    cfg.pinn.use_theta_proxy = args.source == "synthetic"

    if args.source == "fastf1":
        # The thermo-mechanical law is calibrated on the physics bench, where
        # ground truth exists; on real telemetry only the quantities that change
        # between circuits or tire batches are fitted.
        # See config.REAL_DATA_FREE_PARAMS for the full argument.
        free = tuple(args.free_params) if args.free_params else REAL_DATA_FREE_PARAMS
        unknown = set(free) - set(LEARNABLE)
        if unknown:
            raise SystemExit(f"unknown parameters in --free-params: {sorted(unknown)}")
        for name in LEARNABLE:
            if name not in free:
                setattr(cfg.physics, f"{name}_init", float(getattr(GROUND_TRUTH, name)))
        cfg.pinn.free_params = free

        # The weight of the data term should scale with data quality. Synthetic
        # timing has sigma ~0.06 s, so its term drops to ~0.004 and stops pulling
        # on the gradient. A real lap has sigma ~0.5 s from traffic, wind and
        # driving, and its term plateaus around ~0.25: at the same weight it
        # would dominate forever and drag the network away from the ODE. The
        # weight is lowered so physics still counts once the noise floor is hit.
        cfg.pinn.w_data_delta = 5.0
    return cfg


def load_data(cfg: Config, args: argparse.Namespace, progress=None):
    """Synthetic bench, one real race, or several real races combined.

    `progress`, a `data_fastf1.LoadProgress`, follows a real-data load race by
    race (the interface draws it).
    """
    if cfg.data.source == "synthetic":
        from tirepinn import data_synthetic

        return data_synthetic.generate(cfg.data, cfg.physics, cfg.ranges, seed=args.seed)
    from tirepinn import data_fastf1

    if len(args.gp) == 1:
        data = data_fastf1.build_one(cfg.data, cfg.physics, progress)
    else:
        data = data_fastf1.build_multi_dataset(cfg.data, cfg.physics, args.gp, progress=progress)

    if args.aggregate_context:
        data = aggregate_context_by_race(data, args.aggregate_context)
        print(f"  Context collapsed to race medians: {', '.join(args.aggregate_context)}")
    return data


def train_models(cfg: Config, args: argparse.Namespace, train, out: Path) -> dict:
    """Train the PINN and, unless disabled, fit the two baselines."""
    from tirepinn.pinn import compute_device

    print("[1/4] Training the PINN ...")
    print(f"      device: {compute_device()[1]}")
    t0 = time.perf_counter()
    pinn = TirePINN(cfg)
    pinn.build(train)
    pinn.train(out)
    print(f"      done in {time.perf_counter() - t0:.1f} s\n")
    models = {"PINN": pinn}

    if args.no_baselines:
        print("[2/4] Baselines skipped\n")
        return models

    print("[2/4] Fitting baselines ...")
    models["Linear (classic)"] = LinearDegBaseline(cfg.physics).fit(train)
    models["LSTM (black box)"] = LSTMBaseline(
        cfg.physics, epochs=200 if args.quick else args.lstm_epochs, seed=args.seed
    ).fit(train)
    print("      done\n")
    return models


def parameter_recovery_table(pinn: TirePINN, free_params: tuple[str, ...]) -> str:
    """Estimated vs true physical parameters. Only meaningful on the synthetic bench."""
    rows = parameter_recovery(pinn.learned_params(), GROUND_TRUTH, free_params)
    mean_error = np.mean([rel_error for *_, rel_error in rows])
    lines = [
        "",
        "Physical parameter recovery (inverse problem)",
        f"{'Parameter':10s} {'Estimated':>10s} {'True':>10s} {'Rel. error':>11s}",
        "-" * 45,
    ]
    lines += [f"{n:10s} {est:10.4f} {ref:10.4f} {rel:10.1f}%" for n, est, ref, rel in rows]
    lines.append(f"{'':10s} {'':>10s} {'mean':>10s} {mean_error:10.1f}%")
    return "\n".join(lines)


def save_figures(models: dict, pinn: TirePINN, test, cfg: Config, out: Path) -> None:
    """Write the six figures of the report into `out`."""
    synthetic = cfg.data.source == "synthetic"
    loss_labels = ["Thermal ODE", "Wear ODE", "Bound d<=dmax", "Data: pace"]
    if cfg.pinn.use_theta_proxy:
        loss_labels.append("Data: temperature")

    plots.plot_stint_grid(models, test, cfg.physics, out / "01_stints.png")
    plots.plot_extrapolation(models, test, cfg.physics, out / "02_extrapolation.png")
    plots.plot_latent_states(pinn, test, cfg.physics, out / "03_latent_states.png")
    plots.plot_parameter_convergence(
        pinn.var_history, GROUND_TRUTH if synthetic else None, out / "04_parameters.png"
    )
    plots.plot_loss_history(pinn.loss_history, out / "05_loss.png", loss_labels)
    plots.plot_cliff_map(pinn, cfg.physics, out / "06_cliff_map.png")


def main() -> int:
    args = parse_args()
    cfg = build_config(args)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("F1 tire degradation PINN")
    print("=" * 78)

    data = load_data(cfg, args)
    print(data.describe())
    train, test = data.split(cfg.data.test_fraction, seed=args.seed)
    print(f"  Split by stint: {len(train)} train / {len(test)} test\n")

    models = train_models(cfg, args, train, out)
    pinn = models["PINN"]

    print("[3/4] Evaluating on unseen stints ...\n")
    metrics = [evaluate(name, m.predict_stint, test, cfg.physics) for name, m in models.items()]
    report = format_report(metrics)
    print(report)

    recovery_txt = ""
    if cfg.data.source == "synthetic":
        recovery_txt = parameter_recovery_table(pinn, cfg.pinn.free_params)
        print(recovery_txt)

    print("\n[4/4] Generating figures ...")
    save_figures(models, pinn, test, cfg, out)
    pinn.save(out)
    cfg.to_json(str(out / "config.json"))
    with open(out / "report.txt", "w", encoding="utf-8") as fh:
        fh.write(data.describe() + "\n\n" + report + "\n" + recovery_txt + "\n")

    print(f"      figures, model and report in {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
