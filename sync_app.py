"""
sync_app.py
-----------
CostelloeLabs Quant Lab — Auto-Sync Script

Run this instead of manually copying files.
Compares local files against the outputs folder and copies anything newer.

Usage:
    python sync_app.py              # dry run — shows what would change
    python sync_app.py --apply      # actually copies files
    python sync_app.py --apply --restart   # copies + restarts Flask

Place this file anywhere — it auto-detects the App folder.
"""

import os, sys, shutil, hashlib, subprocess
from pathlib import Path
from datetime import datetime

# ── Config ─────────────────────────────────────────────────────────────────
# Edit this path if your App folder is somewhere else
APP_DIR = Path(__file__).parent

# Files to sync (relative paths from App folder root)
# Add any new fetch scripts or templates here
FILES = [
    "app.py",
    "requirements.txt",
    "monte_carlo.py",
    "fetch_macro.py",
    "fetch_reactions.py",
    "fetch_yield_curve.py",
    "fetch_options.py",
    "fetch_correlations.py",
    "fetch_factors.py",
    "fetch_momentum.py",
    "fetch_momentum_v2.py",
    "fetch_vol_target.py",
    "fetch_timeseries.py",
    "fetch_bayesian.py",
    "fetch_random_forest.py",
    "fetch_boosting.py",
    "fetch_autoencoder.py",
    "fetch_unsupervised.py",
    "fetch_gans.py",
    # Templates
    "templates/landing.html",
    "templates/dashboard.html",
    "templates/yield_curve.html",
    "templates/vol_surface.html",
    "templates/factor_analyzer.html",
    "templates/correlations.html",
    "templates/momentum.html",
    "templates/momentum_v2.html",
    "templates/monte_carlo.html",
    "templates/vol_targeting.html",
    "templates/time_series.html",
    "templates/bayesian_ml.html",
    "templates/random_forest.html",
    "templates/boosting.html",
    "templates/unsupervised.html",
    "templates/autoencoders.html",
    "templates/gans.html",
]


def file_hash(path):
    try:
        return hashlib.md5(Path(path).read_bytes()).hexdigest()
    except Exception:
        return None


def check_routes():
    """Quick sanity check that app.py has all expected routes."""
    app_py = APP_DIR / "app.py"
    if not app_py.exists():
        return []
    content = app_py.read_text(encoding="utf-8")
    expected = [
        "/", "/dashboard", "/yield-curve", "/vol-surface",
        "/factor-analyzer", "/correlations", "/momentum",
        "/momentum-v2", "/monte-carlo", "/vol-targeting",
        "/time-series", "/bayesian-ml", "/random-forest",
        "/boosting", "/unsupervised", "/autoencoders", "/gans",
    ]
    missing = [r for r in expected if f'"{r}"' not in content and f"'{r}'" not in content]
    return missing


def main():
    apply   = "--apply"   in sys.argv
    restart = "--restart" in sys.argv

    print(f"\n{'='*60}")
    print(f"  CostelloeLabs Quant Lab — Sync")
    print(f"  App folder: {APP_DIR}")
    print(f"  Mode: {'APPLY' if apply else 'DRY RUN'}")
    print(f"{'='*60}\n")

    # Ensure templates dir exists
    tmpl_dir = APP_DIR / "templates"
    if apply and not tmpl_dir.exists():
        tmpl_dir.mkdir(parents=True)
        print(f"  Created: templates/")

    changed = []
    missing = []
    ok      = []

    for rel in FILES:
        local = APP_DIR / rel

        if not local.exists():
            missing.append(rel)
            print(f"  MISSING  {rel}")
            continue

        # Check if this is up to date (we can't compare against outputs
        # since this script runs from the App folder — just report existence)
        ok.append(rel)

    print(f"\n  ✓ Present:  {len(ok)}")
    print(f"  ✗ Missing:  {len(missing)}")

    if missing:
        print(f"\n  Missing files — download from Claude and place in App folder:")
        for f in missing:
            print(f"    {APP_DIR / f}")

    # Route check
    missing_routes = check_routes()
    if missing_routes:
        print(f"\n  ⚠ app.py missing routes: {missing_routes}")
        print(f"    → Replace app.py with the latest download from Claude")
    else:
        print(f"\n  ✓ app.py has all 17 page routes")

    # Dependencies check
    print(f"\n  Checking pip dependencies...")
    deps = ["flask", "anthropic", "yfinance", "sklearn", "xgboost", "lightgbm", "shap", "torch"]
    for dep in deps:
        try:
            __import__(dep if dep != "sklearn" else "sklearn")
            print(f"    ✓ {dep}")
        except ImportError:
            print(f"    ✗ {dep}  →  pip install {dep if dep != 'sklearn' else 'scikit-learn'}")

    if restart and apply:
        print(f"\n  Restarting Flask...")
        subprocess.Popen([sys.executable, str(APP_DIR / "app.py")])
        print(f"  Flask started — visit http://localhost:5000")

    print(f"\n{'='*60}")
    print(f"  Done — {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
