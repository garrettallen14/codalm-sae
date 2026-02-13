#!/usr/bin/env python3
"""
CodaLM-SAE: Unified reproduction script.

Runs all experiments and prints the v1/v2/v3 comparison table.

Usage:
    python reproduce.py                     # Full run
    python reproduce.py --skip-training     # Skip exp 01 if checkpoints exist
    python reproduce.py --experiment 3      # Run single experiment
    python reproduce.py --verify-only       # Just check results and print table
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
EXPERIMENTS = [
    ("01_train_models", "Train all 3 CodaLMs"),
    ("02_same_era", "Same-era classification (Section 4.1)"),
    ("03_temporal", "Temporal transfer (Section 4.2)"),
    ("04_cross_ocean", "Cross-ocean transfer (Section 4.3)"),
    ("05_steering", "Causal steering (Section 4.4)"),
    ("06_controls", "Controls: null/shuffle/ablation (Section 4.5)"),
    ("07_galapagos", "Galapagos temporal (Section 4.6)"),
]

PYTHON = sys.executable


def run_experiment(exp_name, desc):
    """Run a single experiment script."""
    script = ROOT / "experiments" / f"{exp_name}.py"
    if not script.exists():
        print(f"  ERROR: {script} not found")
        return False

    print(f"\n{'='*60}")
    print(f"  {exp_name}: {desc}")
    print(f"{'='*60}")

    start = time.time()
    result = subprocess.run(
        [PYTHON, str(script)],
        cwd=str(ROOT),
        capture_output=False,
    )
    elapsed = time.time() - start
    print(f"  Completed in {elapsed:.0f}s (exit code {result.returncode})")
    return result.returncode == 0


def check_results():
    """Check which result files exist."""
    status = {}
    for exp_name, _ in EXPERIMENTS:
        result_file = RESULTS / f"{exp_name}.json"
        status[exp_name] = result_file.exists()
    return status


def load_result(name):
    """Load a result JSON file, or None if missing."""
    path = RESULTS / f"{name}.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


def print_comparison_table():
    """Print the v1/v2/v3 comparison table."""
    print(f"\n{'='*70}")
    print("  CODALM-SAE COMPARISON TABLE: V1 vs V2 vs V3")
    print(f"{'='*70}")

    # Same-era classification
    r02 = load_result("02_same_era")
    if r02:
        print(f"\n  Section 4.1: Same-era classification")
        print(f"  {'Metric':<30} {'V1':>10} {'V2':>10} {'V3':>10}")
        print(f"  {'-'*60}")
        print(f"  {'SAE accuracy':<30} "
              f"{r02['v1']['sae_accuracy_mean']*100:>9.1f}% "
              f"{r02['v2']['sae_accuracy_mean']*100:>9.1f}% "
              f"{r02['v3']['sae_accuracy_mean']*100:>9.1f}%")
        print(f"  {'Raw activations':<30} "
              f"{r02['v1']['raw_accuracy_mean']*100:>9.1f}% "
              f"{r02['v2']['raw_accuracy_mean']*100:>9.1f}% "
              f"{r02['v3']['raw_accuracy_mean']*100:>9.1f}%")

    # Temporal transfer
    r03 = load_result("03_temporal")
    if r03:
        print(f"\n  Section 4.2: Temporal transfer (balanced)")
        print(f"  {'Metric':<30} {'V1':>10} {'V2':>10} {'V3':>10}")
        print(f"  {'-'*60}")
        print(f"  {'SAE balanced mean':<30} "
              f"{r03['v1']['balanced_mean']*100:>9.1f}% "
              f"{r03['v2']['balanced_mean']*100:>9.1f}% "
              f"{r03['v3']['balanced_mean']*100:>9.1f}%")
        print(f"  {'ICI baseline':<30} "
              f"{'---':>10} {'---':>10} "
              f"{r03['ici_baseline']['balanced_mean']*100:>9.1f}%")

    # Cross-ocean
    r04 = load_result("04_cross_ocean")
    if r04:
        print(f"\n  Section 4.3: Cross-ocean (Dominica balanced)")
        print(f"  {'Metric':<30} {'V1':>10} {'V2':>10} {'V3':>10}")
        print(f"  {'-'*60}")
        v1b = r04['v1']['dom_balanced_mean']*100 if r04.get('v1') else 0
        v2b = r04['v2']['dom_balanced_mean']*100 if r04.get('v2') else 0
        v3b = r04['v3']['dom_balanced_mean']*100 if r04.get('v3') else 0
        print(f"  {'Dominica balanced':<30} {v1b:>9.1f}% {v2b:>9.1f}% {v3b:>9.1f}%")

    # Steering
    r05 = load_result("05_steering")
    if r05:
        print(f"\n  Section 4.4: Causal steering")
        print(f"  {'Metric':<30} {'V1':>10} {'V2':>10} {'V3':>10}")
        print(f"  {'-'*60}")
        for v in ['v1', 'v2', 'v3']:
            key = 'n_clans_effective' if 'n_clans_effective' in r05[v] else 'n_clans_100pct'
            r05[v].setdefault('n_clans_effective', r05[v]['n_clans_100pct'])
        print(f"  {'Clans effective @100%':<30} "
              f"{r05['v1']['n_clans_effective']:>8d}/7 "
              f"{r05['v2']['n_clans_effective']:>8d}/7 "
              f"{r05['v3']['n_clans_effective']:>8d}/7")
        # Note degeneracy
        for v in ['v1', 'v2', 'v3']:
            if r05[v].get('is_degenerate'):
                attractors = ', '.join(r05[v].get('attractor_clans', []))
                print(f"    {v.upper()} steering is degenerate (attractors: {attractors})")

    # Controls
    r06 = load_result("06_controls")
    if r06:
        print(f"\n  Section 4.5: Controls")
        print(f"  {'Metric':<30} {'V1':>10} {'V2':>10} {'V3':>10}")
        print(f"  {'-'*60}")
        print(f"  {'Null model (shuffled)':<30} "
              f"{r06['v1']['null_model']['shuffled_accuracy']*100:>9.1f}% "
              f"{r06['v2']['null_model']['shuffled_accuracy']*100:>9.1f}% "
              f"{r06['v3']['null_model']['shuffled_accuracy']*100:>9.1f}%")
        print(f"  {'Ablation drop':<30} "
              f"{r06['v1']['ablation']['all_ablated_drop']*100:>9.1f}% "
              f"{r06['v2']['ablation']['all_ablated_drop']*100:>9.1f}% "
              f"{r06['v3']['ablation']['all_ablated_drop']*100:>9.1f}%")

    # Galapagos
    r07 = load_result("07_galapagos")
    if r07:
        print(f"\n  Section 4.6: Galapagos temporal (V3 only)")
        print(f"  {'Metric':<30} {'Value':>10}")
        print(f"  {'-'*40}")
        print(f"  {'Classification balanced':<30} {r07['classification']['balanced_accuracy']*100:>9.1f}%")
        if r07['nearest_centroid']['balanced_accuracy'] is not None:
            print(f"  {'Nearest-centroid balanced':<30} {r07['nearest_centroid']['balanced_accuracy']*100:>9.1f}%")
        print(f"  {'Same-clan similarity':<30} {r07['representational_similarity']['same_clan_mean']:>9.3f}")
        print(f"  {'Diff-clan similarity':<30} {r07['representational_similarity']['diff_clan_mean']:>9.3f}")


def verify_claims():
    """Verify key claims against expected ranges."""
    print(f"\n{'='*60}")
    print("  CLAIM VERIFICATION")
    print(f"{'='*60}")

    checks = []

    r02 = load_result("02_same_era")
    if r02:
        # V1 SAE should be ~96%, V2 ~65%, V3 ~89%
        checks.append(("V1 SAE classification", r02['v1']['sae_accuracy_mean'],
                       0.80, 1.0, "80-100%"))
        checks.append(("V2 SAE classification", r02['v2']['sae_accuracy_mean'],
                       0.45, 0.85, "45-85%"))
        checks.append(("V3 SAE classification", r02['v3']['sae_accuracy_mean'],
                       0.75, 1.0, "75-100%"))

    r03 = load_result("03_temporal")
    if r03:
        checks.append(("V1 temporal transfer", r03['v1']['balanced_mean'],
                       0.40, 0.95, "40-95%"))
        checks.append(("V2 temporal transfer", r03['v2']['balanced_mean'],
                       0.25, 0.75, "25-75%"))
        checks.append(("V3 temporal transfer", r03['v3']['balanced_mean'],
                       0.40, 0.95, "40-95%"))
        checks.append(("ICI baseline stable", r03['ici_baseline']['balanced_mean'],
                       0.50, 0.90, "50-90%"))

    r06 = load_result("06_controls")
    if r06:
        for v in ['v1', 'v2', 'v3']:
            chance = r06[v]['null_model']['chance_level']
            shuffled = r06[v]['null_model']['shuffled_accuracy']
            checks.append((f"{v.upper()} null model near chance", shuffled,
                           chance * 0.5, chance * 3, f"near {chance*100:.0f}%"))

    all_pass = True
    for name, value, lo, hi, expected in checks:
        passed = lo <= value <= hi
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {name}: {value*100:.1f}% (expected {expected})")

    print(f"\n  {'All claims verified' if all_pass else 'Some claims out of range'}")
    return all_pass


def main():
    parser = argparse.ArgumentParser(description="CodaLM-SAE reproduction")
    parser.add_argument("--skip-training", action="store_true",
                        help="Skip experiment 01 if checkpoints exist")
    parser.add_argument("--experiment", type=int,
                        help="Run single experiment (1-7)")
    parser.add_argument("--verify-only", action="store_true",
                        help="Just check results and print table")
    args = parser.parse_args()

    if args.verify_only:
        status = check_results()
        print("Result files:")
        for name, exists in status.items():
            print(f"  {name}: {'found' if exists else 'MISSING'}")
        print_comparison_table()
        verify_claims()
        return

    if args.experiment:
        idx = args.experiment - 1
        if 0 <= idx < len(EXPERIMENTS):
            exp_name, desc = EXPERIMENTS[idx]
            run_experiment(exp_name, desc)
        else:
            print(f"Invalid experiment number: {args.experiment} (valid: 1-{len(EXPERIMENTS)})")
            sys.exit(1)
    else:
        # Run all experiments
        start_total = time.time()
        results_ok = []

        for i, (exp_name, desc) in enumerate(EXPERIMENTS):
            if args.skip_training and exp_name == "01_train_models":
                # Check if all checkpoints exist
                ckpts = [ROOT / "checkpoints" / v / "best.pt" for v in ["v1", "v2", "v3"]]
                if all(c.exists() for c in ckpts):
                    print(f"\n  Skipping 01_train_models (checkpoints exist)")
                    results_ok.append(True)
                    continue

            ok = run_experiment(exp_name, desc)
            results_ok.append(ok)

        total_time = time.time() - start_total
        print(f"\n{'='*60}")
        print(f"  COMPLETE: {sum(results_ok)}/{len(results_ok)} experiments passed "
              f"({total_time:.0f}s total)")
        print(f"{'='*60}")

    # Print comparison table and verify
    print_comparison_table()
    verify_claims()


if __name__ == "__main__":
    main()
