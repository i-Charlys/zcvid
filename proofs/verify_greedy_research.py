"""Rebuild the greedy research proofs and rerun exact finite experiments."""
import os
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
MATHLIB = ROOT / ".mathlib4"
REVISION = "fc4f59e577feb1a4956671bc04ac18aaaf8cd842"


def run(arguments, *, cwd=ROOT, env=None):
    result = subprocess.run(arguments, cwd=cwd, env=env, capture_output=True,
                            text=True, encoding="utf-8", errors="replace")
    print(result.stdout, end="", flush=True)
    if result.stderr:
        print(result.stderr, end="", flush=True)
    if result.returncode:
        raise RuntimeError(f"Command failed with exit code {result.returncode}")
    if "sorryAx" in result.stdout:
        raise RuntimeError("The axiom audit found an unfinished proof")
    return result.stdout.strip()


def main():
    # Lean diagnostics contain Greek identifiers on Windows terminals too.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    elan = shutil.which("elan")
    if elan is None:
        raise RuntimeError("elan must be available on PATH")
    elan_root = Path(elan).resolve().parent.parent
    binaries = elan_root / "toolchains" / "leanprover--lean4---v4.36.0" / "bin"
    lean = str(binaries / "lean.exe")
    lake = str(binaries / "lake.exe")
    env = dict(os.environ)
    env["ELAN_HOME"] = str(elan_root)
    env["PATH"] = str(binaries) + os.pathsep + env.get("PATH", "")
    revision = run(["git", "rev-parse", "HEAD"], cwd=MATHLIB, env=env)
    if revision != REVISION:
        raise RuntimeError("Mathlib must be checked out at the pinned v4.36.0 revision")
    version = run([lean, "--version"], env=env)
    if "version 4.36.0," not in version:
        raise RuntimeError("Lean 4.36.0 is required")
    sources = ROOT / "lean4"
    for name in ["ZcvidCausalFrontier", "ZcvidGreedyFixedPoint",
                 "ZcvidSymmetricFixedPoint", "ZcvidRankOneObstruction"]:
        run([lean, str(sources / f"{name}.lean")], env=env)
    for name in ["ZcvidRealFixedPoint", "ZcvidMatroidGreedy", "ZcvidMatroidFixedPoint",
                 "ZcvidRealRankOneObstruction", "ZcvidGreedyExchange",
                 "ZcvidGreedyScoreWall", "ZcvidNonmatroidFixedPoint", "ZcvidRankOneSearch",
                 "ZcvidPathPhase", "ZcvidPathFourObstruction", "ZcvidDirectionalExchange",
                 "ZcvidDirectionalMonotone", "ZcvidPermutationMonotone", "ZcvidScoreComparisons",
                 "ZcvidDirectionalFixedPoint", "ZcvidScaleRestoration", "ZcvidConeOracle",
                 "ZcvidConeRecognition", "ZcvidGraphRecognition", "ZcvidGraphUniqueness",
                 "ZcvidRankOneMultiplicity", "ZcvidGraphBistability",
                 "ZcvidPathMultiplicityPhase", "ZcvidMatrixBranch", "ZcvidMatrixWallMultiplicity",
                 "ZcvidGraphPsdMultiplicity", "ZcvidGraphMatrixUniqueness",
                 "ZcvidPathMatrixBranches", "ZcvidPathMatrixThresholds", "ZcvidPathMatrixUniqueness",
                 "ZcvidSpectralUniqueness", "ZcvidPathSpectralUniqueness",
                 "ZcvidUniversalPairMultiplicity", "ZcvidStarSpectralUniqueness"]:
        output = MATHLIB / ".lake" / "build" / "lib" / "lean" / f"{name}.olean"
        run([lake, "env", "lean", "-R", str(sources), "-o", str(output),
             str(sources / f"{name}.lean")], cwd=MATHLIB, env=env)
    for name in ["check_greedy_fixed_point.py", "check_symmetric_fixed_point.py",
                 "check_matroid_fixed_point.py", "check_psd_sat_fixed_point.py",
                 "check_rank_one_search.py", "check_path_phase.py", "check_directional_exchange.py",
                 "check_scale_restoration.py", "check_cone_recognition.py",
                 "check_universal_uniqueness.py", "check_path_multiplicity.py",
                 "check_psd_uniqueness.py", "check_path_matrix_uniqueness.py",
                 "check_spectral_uniqueness.py", "check_fixed_scale_families.py"]:
        run([shutil.which("python") or "python", str(ROOT / name)], env=env)
    print("All thirty-eight research proof modules and fifteen exact experiments passed.")


if __name__ == "__main__":
    main()
