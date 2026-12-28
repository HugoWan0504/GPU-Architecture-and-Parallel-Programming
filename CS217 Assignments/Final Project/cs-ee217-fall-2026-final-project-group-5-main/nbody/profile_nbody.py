"""Profile one N-body version and save the results for benchmark_nbody.py."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
SOURCE = Path("src/nbody.cu")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("median_ms", type=float, help="Unprofiled median")
    parser.add_argument("output", type=Path, help="Profile metadata JSON path")
    parser.add_argument("--source-ref", help="Profile src/nbody.cu from this Git ref")
    args = parser.parse_args()

    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip()
    print(f"Profiling {args.version} on {gpu}", flush=True)

    with TemporaryDirectory(prefix="nbody-profile-") as tmp:
        work = Path(tmp)
        build = ROOT
        if args.source_ref:
            build = work / "build-copy"
            build.mkdir()
            shutil.copy2(ROOT / "Makefile", build)
            for folder in ("src", "harness"):
                shutil.copytree(ROOT / folder, build / folder)
            source = subprocess.check_output(
                ["git", "show", f"{args.source_ref}:./{SOURCE}"], cwd=ROOT
            )
            (build / SOURCE).write_bytes(source)

        source_hash = hashlib.sha256((build / SOURCE).read_bytes()).hexdigest()
        subprocess.run(["make"], cwd=build, check=True)
        trace = work / "profile"
        subprocess.run(
            ["nsys", "profile", "--trace=cuda", "--sample=none", "--cpuctxsw=none",
             f"--output={trace}", "./bench", "--n", "16384", "--steps", "20",
             "--seed", "1", "--output", str(work / "out.bin")],
            cwd=build, check=True,
        )
        summary = subprocess.check_output(
            ["nsys", "stats", "--report", "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum", f"{trace}.nsys-rep"],
            cwd=build, text=True,
        )

    print(summary, end="")
    kernel_summary = summary.split("** CUDA GPU Kernel Summary", 1)[-1]
    kernel_summary = kernel_summary.split("** CUDA GPU MemOps Summary", 1)[0]
    kernel_summary = kernel_summary.split("** CUDA API Summary", 1)[0]
    kernels = {}
    row_pattern = (
        r"^[ \t]*[\d.]+[ \t]+([\d,]+)"
        r"(?:[ \t]+[\d,.]+){6}[ \t]+"
        r"(?:void[ \t]+)?(\w+)[ \t]*(?:<.*>)?[ \t]*\("
    )
    for total, name in re.findall(row_pattern, kernel_summary, re.MULTILINE):
        entry = kernels.setdefault(name, {"share": 0.0, "total_ns": 0})
        entry["total_ns"] += int(total.replace(",", ""))

    all_kernel_ns = sum(entry["total_ns"] for entry in kernels.values())
    if all_kernel_ns:
        for entry in kernels.values():
            entry["share"] = 100 * entry["total_ns"] / all_kernel_ns
    if not kernels:
        raise RuntimeError("Could not read kernel rows from the Nsight summary.")
    largest = max(kernels, key=lambda name: kernels[name]["total_ns"])
    data = {
        "version": args.version, "median_ms": args.median_ms, "gpu": gpu,
        "source_sha256": source_hash, "largest_kernel": largest, "kernels": kernels,
    }
    args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"Largest kernel: {largest} ({kernels[largest]['share']:.1f}%)")
    print(f"Profile metadata: {args.output}")


if __name__ == "__main__":
    main()
