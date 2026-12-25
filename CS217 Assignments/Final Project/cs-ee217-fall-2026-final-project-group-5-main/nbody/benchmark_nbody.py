"""Run and verify three N-body benchmarks and print a Markdown journal row."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def run_checked(command):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        print(result.stdout + result.stderr, end="", flush=True)
        result.check_returncode()
    return result.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("profile", type=Path, help="Preceding version's profile JSON")
    parser.add_argument("--target", help="Override the largest kernel from the profile")
    parser.add_argument("--baseline-ms", type=float, default=888.319)
    args = parser.parse_args()
    prior = json.loads(args.profile.read_text(encoding="utf-8"))
    if args.version.casefold() == prior["version"].casefold():
        parser.error("Use a different version label from the profiled version.")
    kernel = args.target or prior["largest_kernel"]
    if kernel not in prior["kernels"]:
        parser.error(f"{kernel} is absent from the preceding profile.")
    gpu = run_checked(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    ).strip()
    if gpu != prior["gpu"]:
        parser.error(f"Current GPU is {gpu}. The profile used {prior['gpu']}.")
    source = (ROOT / "src/nbody.cu").read_bytes()
    if hashlib.sha256(source).hexdigest() == prior["source_sha256"]:
        parser.error("src/nbody.cu still matches the profiled version.")
    golden = ROOT / "tests/golden_n16384_steps20_seed1.bin"
    if not golden.is_file():
        raise FileNotFoundError(golden)

    print(run_checked(["make"]), end="", flush=True)
    times = []
    with TemporaryDirectory(prefix="nbody-benchmark-") as tmp:
        for index in range(1, 4):
            output = Path(tmp) / f"run-{index}.bin"
            bench = run_checked(
                ["./bench", "--n", "16384", "--steps", "20", "--seed", "1",
                 "--output", str(output)]
            )
            timing = re.search(r"^TIME_MS:\s+([\d.]+)", bench, re.MULTILINE)
            if timing is None:
                raise RuntimeError(f"Missing TIME_MS in run {index}:\n{bench}")
            elapsed = float(timing.group(1))
            print(f"\n{args.version} run {index}: {elapsed:.3f} ms", flush=True)
            print(run_checked(["./verify", str(output), str(golden)]), end="", flush=True)
            times.append(elapsed)

    median_ms = median(times)
    speedup = args.baseline_ms / median_ms
    share = prior["kernels"][kernel]["share"]
    print(f"\n{args.version} median: {median_ms:.3f} ms")
    print(f"Speedup vs. {prior['version']}: {prior['median_ms'] / median_ms:.3f}×")
    print(f"Speedup vs. baseline: {speedup:.3f}×")
    runs = " | ".join(f"{elapsed:.3f}" for elapsed in times)
    print("\nJournal row")
    print(f"| {args.version} | {runs} | {median_ms:.3f} | {speedup:.3f}× | "
          f"`{kernel}` | {share:.1f}% |")


if __name__ == "__main__":
    main()
