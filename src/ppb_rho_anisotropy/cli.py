"""Command-line interface for pPb exclusive rho0 -> pi+pi- anisotropy predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

from .kinematics import run_kinematic_study
from .plotting import run_all_plots
from .star_pau_benchmark import run_star_pau_benchmark
from .theory import run_theory_predictions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ppb-rho-anisotropy",
        description=(
            "First-principles QCD+QED predictions and relativistic fiducial-acceptance "
            "calculations for cos(2*DeltaPhi) modulations in exclusive pPb -> p + rho0 + Pb "
            "collisions at sqrt(s_NN) = 8.16 TeV."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Output directory for JSON prediction tables and diagnostic PNG figures (default: results/).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("theory", help="Run coordinate-space QCD+QED theory predictions and ALICE/STAR benchmarks.")
    sub.add_parser("star-benchmark", help="Run STAR 200 GeV p+Au Roman-Pot channel-fraction benchmark.")

    p_kin = sub.add_parser("kinematics", help="Run relativistic 4-vector unpolarized fiducial acceptance study.")
    p_kin.add_argument("--n-events", type=int, default=3_000_000, help="MC events per model (default: 3000000).")
    p_kin.add_argument("--n-bins", type=int, default=14, help="Number of DeltaPhi bins for binned estimators (default: 14).")
    p_kin.add_argument("--seed", type=int, default=20261215, help="RNG seed (default: 20261215).")

    sub.add_parser("plots", help="Generate diagnostic figures from JSON outputs in --output-dir.")

    p_all = sub.add_parser("all", help="Run theory, STAR benchmark, kinematics, and plot generation end-to-end.")
    p_all.add_argument("--n-events", type=int, default=3_000_000, help="MC events per model (default: 3000000).")
    p_all.add_argument("--n-bins", type=int, default=14, help="Number of DeltaPhi bins for binned estimators (default: 14).")
    p_all.add_argument("--seed", type=int, default=20261215, help="RNG seed (default: 20261215).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.command in ("theory", "all"):
        run_theory_predictions(output_path=out_dir / "ppb_theory_predictions.json", verbose=True)

    if args.command in ("star-benchmark", "all"):
        run_star_pau_benchmark(output_path=out_dir / "star_pau_rp_benchmark.json", verbose=True)

    if args.command in ("kinematics", "all"):
        run_kinematic_study(
            n_events=args.n_events,
            n_bins=args.n_bins,
            seed=args.seed,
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
