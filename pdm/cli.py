"""Ligne de commande : `pdm run | simulate | predict`."""

from __future__ import annotations

import argparse
import sys

import joblib
import pandas as pd

from .config import SEED


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="pdm", description="Maintenance prédictive : RUL + incertitude + décision.")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="exécute tout le pipeline et écrit outputs/")
    r.add_argument("--units", type=int, default=240)
    r.add_argument("--seed", type=int, default=SEED)
    r.add_argument("--out", default="outputs")
    r.add_argument("--quick", action="store_true", help="version rapide (modèles plus petits)")
    s = sub.add_parser("simulate", help="écrit une flotte simulée en CSV")
    s.add_argument("--units", type=int, default=10)
    s.add_argument("--seed", type=int, default=99)
    s.add_argument("--drift", action="store_true")
    s.add_argument("--out", default="fleet.csv")
    d = sub.add_parser("dashboard", help="ouvre le tableau de bord Streamlit")
    d.add_argument("--model", default="outputs/model.joblib")
    d.add_argument("--port", type=int, default=8501)
    a = sub.add_parser("api", help="lance l'API FastAPI (docs sur /docs)")
    a.add_argument("--model", default="outputs/model.joblib")
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int, default=8000)
    c = sub.add_parser("check-coverage", help="vérifie la garantie de couverture sur plusieurs découpages")
    c.add_argument("--units", type=int, default=240)
    c.add_argument("--repeats", type=int, default=10)
    q = sub.add_parser("predict", help="prédit la RUL d'un CSV (unit,cycle,regime,s1..s12)")
    q.add_argument("--model", default="outputs/model.joblib")
    q.add_argument("--csv", required=True)
    q.add_argument("--out", default="predictions.csv")
    q.add_argument("--alpha", type=float, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.cmd == "run":
            from .pipeline import run

            run(args.units, args.seed, args.out, args.quick)
        elif args.cmd == "simulate":
            from .simulate import simulate_fleet

            simulate_fleet(args.units, args.seed, args.drift).to_csv(args.out, index=False)
            print(f"Flotte écrite dans {args.out}")
        elif args.cmd == "dashboard":
            import os
            import subprocess
            from pathlib import Path

            os.environ["PDM_MODEL"] = args.model
            script = Path(__file__).with_name("dashboard.py")
            return subprocess.call(
                [sys.executable, "-m", "streamlit", "run", str(script), "--server.port", str(args.port)]
            )
        elif args.cmd == "api":
            import os

            import uvicorn

            os.environ["PDM_MODEL"] = args.model
            uvicorn.run("pdm.api:app", host=args.host, port=args.port)
        elif args.cmd == "check-coverage":
            from .validation import coverage_over_splits

            r = coverage_over_splits(args.units, args.repeats)
            print(
                f"Couverture cible {r['target']:.0%} — moyenne {r['mean']:.1%} ± {r['std']:.1%} "
                f"(min {r['min']:.1%}, max {r['max']:.1%}) sur {r['n_repeats']} découpages"
            )
        else:
            from .pipeline import predict_dataframe

            out = predict_dataframe(joblib.load(args.model), pd.read_csv(args.csv), args.alpha)
            out.to_csv(args.out, index=False)
            print(f"{len(out)} prédictions écrites dans {args.out}")
        return 0
    except ModuleNotFoundError as exc:
        print(f'Dépendance manquante ({exc.name}). Installez : pip install -e ".[app]"', file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
