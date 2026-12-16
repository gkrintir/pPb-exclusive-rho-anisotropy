"""Command-line interface for pPb exclusive rho0 -> pi+pi- anisotropy predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .kinematics import run_kinematic_study
from .plotting import run_all_plots
from .star_pau_benchmark import run_star_pau_benchmark
from .theory import run_theory_predictions


def _positive_events(value: str) -> int:
    try:
        ival = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer event count, got '{value}'") from exc
    if ival < 1000:
        raise argparse.ArgumentTypeError(f"--n-events must be >= 1000 for stable harmonic histograms, got {ival}")
    return ival


def _valid_nbins(value: str) -> int:
    try:
        ival = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer bin count, got '{value}'") from exc
    if ival < 8:
        raise argparse.ArgumentTypeError(
            f"--n-bins must be >= 8 to resolve cos(2*DeltaPhi) and cos(4*DeltaPhi) without aliasing, got {ival}"
        )
    return ival


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ppb-rho-anisotropy",
        description=(
            "Coordinate-space QCD+QED spin-density predictions and relativistic 4-vector "
            "fiducial-acceptance calculations for cos(2*DeltaPhi) modulations in exclusive "
            "pPb -> p + rho0 + Pb collisions at sqrt(s_NN) = 8.16 TeV."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Output directory for JSON prediction tables and diagnostic PNG figures (default: results/).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("theory", help="Run coordinate-space spin-density predictions and ALICE/ZEUS benchmarks.")
    sub.add_parser("star-benchmark", help="Run exploratory joint-vector STAR 200 GeV p+Au study.")

    p_kin = sub.add_parser("kinematics", help="Run relativistic 4-vector fiducial acceptance and decay propagation.")
    p_kin.add_argument("--n-events", type=_positive_events, default=3_000_000, help="MC events per model (>=1000).")
    p_kin.add_argument("--n-bins", type=_valid_nbins, default=14, help="DeltaPhi bins (>=8, default: 14).")
    p_kin.add_argument("--seed", type=int, default=20261215, help="RNG seed (default: 20261215).")

    sub.add_parser("plots", help="Generate diagnostic figures from JSON outputs in --output-dir.")

    p_all = sub.add_parser("all", help="Run theory, STAR study, kinematics + decay propagation, and plots end-to-end.")
    p_all.add_argument("--n-events", type=_positive_events, default=3_000_000, help="MC events per model (>=1000).")
    p_all.add_argument("--n-bins", type=_valid_nbins, default=14, help="DeltaPhi bins (>=8, default: 14).")
    p_all.add_argument("--seed", type=int, default=20261215, help="RNG seed (default: 20261215).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    th_res = None
    if args.command in ("theory", "all"):
        th_res = run_theory_predictions(output_path=out_dir / "ppb_theory_predictions.json", verbose=True)

    if args.command in ("star-benchmark", "all"):
        run_star_pau_benchmark(output_path=out_dir / "star_pau_rp_benchmark.json", verbose=True)

    if args.command in ("kinematics", "all"):
        if th_res is None and (out_dir / "ppb_theory_predictions.json").is_file():
            th_res = json.loads((out_dir / "ppb_theory_predictions.json").read_text(encoding="utf-8"))
        run_kinematic_study(
            n_events=args.n_events,
            n_bins=args.n_bins,
            seed=args.seed,
            theory_results=th_res,
            output_path=out_dir / "kinematic_acceptance_scan.json",
            verbose=True,
        )

    if args.command in ("plots", "all"):
        figs = run_all_plots(out_dir)
        for fp in figs:
            print(f"Saved figure: {fp}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
