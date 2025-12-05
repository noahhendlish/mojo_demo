import os
import time
import shutil
import subprocess
import sys
from pathlib import Path
import time

try:
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
except ImportError:
    plt = None
    mcolors = None
    print("matplotlib not installed; plots will be skipped.")


def _python_deps_available() -> bool:
    try:
        import numpy  # noqa: F401

        return True
    except ImportError:
        return False


PYTHON_DEPS_PRESENT = _python_deps_available()


def _max_sdk_available() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("max") is not None
    except Exception:
        return False


MAX_SDK_PRESENT = _max_sdk_available()

FAST_DEMO = os.environ.get("FAST_DEMO", "0") == "1"
#MOJO_BUILTIN_ALGO = os.environ.get("MOJO_BUILTIN_ALGO", "tiled")

SIZES = [256, 512, 1024, 2048, 4096]
# Use available hardware threads for parallel benchmarks (fall back to 1)
DEFAULT_THREADS = max(1, os.cpu_count() or 1)
THREAD_SWEEP = [1, 2, 4, 8, 16]

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)

# Limits for naive implementations to avoid excessive runtimes
# Keep Python aligned with matmul_python.py which refuses sizes above 512.
PYTHON_NAIVE_LIMIT = 1024
CPP_NAIVE_LIMIT = 1500
MOJO_NAIVE_LIMIT = 2500
MOJO_VECTOR_LIMIT = 3000
#MOJO_BUILT_IN_LIMIT = 3000
THREAD_SIZE_LIMITS = {1: 1024, 2: 1024, 4: 1024, 8: 1024} if FAST_DEMO else {}
BASELINE_FAST_DEMO_LIMIT = 1024 if FAST_DEMO else None

def _parse_float_output(stdout: str) -> float | None:
    """Return the last parseable float in stdout, or None if missing."""

    for line in reversed(stdout.splitlines()):
        try:
            return float(line.strip())
        except ValueError:
            continue
    return None


def run_python(N, type):
    if not PYTHON_DEPS_PRESENT:
        print("Python dependencies not installed; skipping Python benchmarks.")
        return None

    try:
        result = subprocess.run(
            ["python", "matmul_python.py", str(N), "--type", type],
            capture_output=True, text=True, check=True
        )
        #return float(result.stdout.strip())
        parsed = _parse_float_output(result.stdout)
        if parsed is None:
            print(
                f"Python {type} returned no numeric timing for N={N}. Raw output:\n"
                f"{result.stdout}"
            )
            return None
        return parsed
    except subprocess.CalledProcessError as e:
        print(f"Python {type} failed: {e}")
        return None


def run_numpy_mm(N: int, num_threads: int, *, cwd: Path | None = None):
    if not PYTHON_DEPS_PRESENT:
        print("NumPy not installed; skipping NumPy mm benchmark.")
        return None

    env = os.environ.copy()
    for var in THREAD_ENV_VARS:
        env[var] = str(num_threads)

    try:
        result = subprocess.run(
            ["python", "matmul_python.py", str(N), "--type", "numpy"],
            capture_output=True,
            text=True,
            check=True,
            cwd=cwd,
            env=env,
        )
        return float(result.stdout.strip())
    except subprocess.CalledProcessError as e:
        print(f"NumPy mm failed: {e}")
        print(f"Stderr: {e.stderr}")
        return None

def run_cpp(N, type):
    # Map old type names to new flag values if necessary, or just pass them through
    # matmul.cpp expects: naive, opt (or optimized), opt_hw (or optimized_hw)
    # run_benchmarks.py uses: matmul_naive, matmul_optimized, matmul_optimized_hw
    
    mode = type
    if type == "matmul_naive":
        mode = "naive"
    elif type == "matmul_optimized":
        mode = "optimized"
    elif type == "matmul_optimized_hw":
        mode = "optimized_hw"

    # Get thread count from env var, default to 1
    threads = os.environ.get("OMP_NUM_THREADS", "1")

    try:
        result = subprocess.run(
            ["./matmul_cpp", "-n", str(N), "-t", str(threads), "-m", mode],
            capture_output=True, text=True, check=True
        )
        #return float(result.stdout.strip())
        return _parse_float_output(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"C++ {type} failed: {e}")
        return None

def find_mojo_command():
    """Return a command list that can invoke mojo, or None if unavailable."""

    if shutil.which("mojo"):
        return ["mojo"]

    pixi_manifest = Path("../modular/mojo/pixi.toml")
    if pixi_manifest.exists():
        return ["pixi", "run", "--manifest-path", str(pixi_manifest), "mojo"]

    return None


def run_mojo(N, type, num_workers):
    # Run mojo using conda run to ensure environment is set up correctly
    mojo_cmd = ["/opt/miniconda3/bin/conda", "run", "-n", "mm", "mojo"]
    if not os.path.exists("/opt/miniconda3/bin/conda"):
        mojo_cmd = ["conda", "run", "-n", "mm", "mojo"]

    try:
        cmd = mojo_cmd + ["matmul.mojo", str(N), type, str(num_workers)]
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
        )
        #return float(result.stdout.strip())
        return _parse_float_output(result.stdout)
    except subprocess.CalledProcessError as e:
        print(f"Mojo {type} failed: {e}")
        print(f"Stderr: {e.stderr}")
        return None


def run_mojo_builtin_mm(N: int, algorithm: str, *, cwd: Path | None = None):
    """Run the MAX custom matmul sample (python driver).

    The sample mirrors the tutorial code that exercises the MAX
    MatrixMultiplication kernels. It requires the MAX SDK and a
    `kernels/` directory next to the driver script.
    """

    script = Path(__file__).resolve().parent / "mojo_builtin_mm.py"
    if not script.exists():
        print(f"Missing MAX matmul driver: {script}")
        return None

    if not MAX_SDK_PRESENT:
        print("MAX SDK not installed; skipping Mojo built-in mm benchmark.")
        return None

    kernels_dir = script.parent / "kernels"
    if not kernels_dir.exists():
        print(f"Missing MAX kernels directory at {kernels_dir}; skipping.")
        return None

    env = os.environ.copy()
    env.setdefault("PYTHONWARNINGS", "ignore")

    try:
        result = subprocess.run(
            [sys.executable, str(script), str(N), "--algorithm", algorithm],
            capture_output=True,
            text=True,
            check=True,
            cwd=cwd,
            env=env,
        )
        #return float(result.stdout.strip())
        parsed = _parse_float_output(result.stdout)
        if parsed is None:
            print(
                f"MAX matmul ({algorithm}) returned no numeric timing for N={N}. Raw output:\n"
                f"{result.stdout}"
            )
            return None
        return parsed
    except subprocess.CalledProcessError as e:
        print(f"MAX matmul ({algorithm}) failed: {e}")
        if e.stdout:
            print(f"Stdout: {e.stdout}")
        if e.stderr:
            print(f"Stderr: {e.stderr}")
        return None


def mojo_workers_for(default_workers: int) -> int:
    override = os.environ.get("MOJO_NUM_WORKERS")
    return int(override) if override else default_workers

def main():
    # Ensure all relative paths resolve from the benchmark directory even when
    # the script is invoked from elsewhere.
    script_dir = Path(__file__).resolve().parent
    os.chdir(script_dir)

    # Use available hardware threads unless explicitly overridden for C++
    # (OpenMP) or Mojo worker count.
    os.environ.setdefault("OMP_NUM_THREADS", str(DEFAULT_THREADS))

    # Collect a Python baseline first (single-threaded reference).
    baseline_results = {
        "Python Naive": [],
        "Python NumPy": [],
        "NumPy mm": [],
        "C++ matmul_naive": [],
        "C++ matmul_optimized": [],
        "C++ matmul_optimized_hw": [],
        "Mojo Typed": [],
        "Mojo Vectorized": [],
    }

    print("Compiling C++...")
    # subprocess.run(["make", "clean"], check=True, cwd=script_dir)
    # subprocess.run(["make"], check=True, cwd=script_dir)
    
    # Compile directly to ensure correct flags
    compile_cmd = [
        "clang++", "-O3", "-Xpreprocessor", "-fopenmp",
        "-I/opt/homebrew/opt/libomp/include",
        "-L/opt/homebrew/opt/libomp/lib", "-lomp",
        "matmul.cpp", "-o", "matmul_cpp"
    ]
    try:
        subprocess.run(compile_cmd, check=True, cwd=script_dir)
    except subprocess.CalledProcessError as e:
        print(f"Compilation failed: {e}")
        sys.exit(1)

    print("\nBaseline (single-thread) timing sweep")
    print(
        f"{'Size':<10} {'Py Naive':<15} {'Py NumPy':<15} {'NumPy mm':<15}"
        f" {'C++ naive':<15} {'C++ opt':<15} {'C++ opt_hw':<15}"
        f" {'Mojo Typed':<15} {'Mojo Vectorized':<15}"
    )
    for N in SIZES:
        print(f"Running baseline for N={N}...")

        # Python Naive
        if N <= PYTHON_NAIVE_LIMIT:
            baseline_results["Python Naive"].append(run_python(N, "naive"))
        else:
            # Extrapolate from the last valid run (assuming O(N^3))
            last_n = SIZES[SIZES.index(N) - 1]
            last_time = baseline_results["Python Naive"][-1]
            if last_time is not None:
                estimated_time = last_time * (N / last_n) ** 3
                baseline_results["Python Naive"].append(estimated_time)
                print(f"Estimating Python Naive for N={N}: {estimated_time:.2f} ms")
            else:
                baseline_results["Python Naive"].append(None)

        # Python NumPy
        baseline_results["Python NumPy"].append(run_python(N, "numpy"))

        # NumPy mm baseline (1 thread, to match single-thread baselines)
        baseline_results["NumPy mm"].append(run_numpy_mm(N, 1, cwd=script_dir))

        # C++ kernels (single threaded baselines)
        os.environ["OMP_NUM_THREADS"] = "1"
        if N <= CPP_NAIVE_LIMIT:
            baseline_results["C++ matmul_naive"].append(run_cpp(N, "matmul_naive"))
        else:
            baseline_results["C++ matmul_naive"].append(None)

        if BASELINE_FAST_DEMO_LIMIT is None or N <= BASELINE_FAST_DEMO_LIMIT:
            baseline_results["C++ matmul_optimized"].append(
                run_cpp(N, "matmul_optimized")
            )
            baseline_results["C++ matmul_optimized_hw"].append(
                run_cpp(N, "matmul_optimized_hw")
            )
        else:
            print(
                f"Skipping C++ baselines for N={N} in FAST_DEMO mode (limit {BASELINE_FAST_DEMO_LIMIT})."
            )
            baseline_results["C++ matmul_optimized"].append(None)
            baseline_results["C++ matmul_optimized_hw"].append(None)

        # Mojo typed/vectorized use one worker to isolate SIMD impact
        if N <= MOJO_NAIVE_LIMIT:
            baseline_results["Mojo Typed"].append(run_mojo(N, "typed", 1))
        else:
            baseline_results["Mojo Typed"].append(None)

        if N <= MOJO_VECTOR_LIMIT:
            baseline_results["Mojo Vectorized"].append(run_mojo(N, "vec", 1))
        else:
            baseline_results["Mojo Vectorized"].append(None)

        # if N <= MOJO_BUILT_IN_LIMIT:
        #     baseline_results["Mojo Built-in mm"].append(
        #         run_mojo_builtin_mm(N, MOJO_BUILTIN_ALGO, cwd=script_dir)
        #     )
        # else:
        #     baseline_results["Mojo Built-in mm"].append(None)

        row = [
            f"{baseline_results['Python Naive'][-1]:.2f}" if baseline_results['Python Naive'][-1] is not None else "N/A",
            f"{baseline_results['Python NumPy'][-1]:.2f}" if baseline_results['Python NumPy'][-1] is not None else "N/A",
            f"{baseline_results['NumPy mm'][-1]:.2f}" if baseline_results['NumPy mm'][-1] is not None else "N/A",
            f"{baseline_results['C++ matmul_naive'][-1]:.2f}" if baseline_results['C++ matmul_naive'][-1] is not None else "N/A",
            f"{baseline_results['C++ matmul_optimized'][-1]:.2f}" if baseline_results['C++ matmul_optimized'][-1] is not None else "N/A",
            f"{baseline_results['C++ matmul_optimized_hw'][-1]:.2f}" if baseline_results['C++ matmul_optimized_hw'][-1] is not None else "N/A",
            f"{baseline_results['Mojo Typed'][-1]:.2f}" if baseline_results['Mojo Typed'][-1] is not None else "N/A",
            f"{baseline_results['Mojo Vectorized'][-1]:.2f}" if baseline_results['Mojo Vectorized'][-1] is not None else "N/A",
            #f"{baseline_results['Mojo Built-in mm'][-1]:.2f}" if baseline_results['Mojo Built-in mm'][-1] is not None else "N/A",
        ]
        print(
            f"{N:<10} {row[0]:<15} {row[1]:<15} {row[2]:<15} {row[3]:<15}"
            f" {row[4]:<15} {row[5]:<15} {row[6]:<15} {row[7]:<15}"
        )

    # Parallel/optimized sweeps per thread count
    thread_results = {}
    for threads in THREAD_SWEEP:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        mojo_workers = mojo_workers_for(threads)
        thread_results[threads] = {
            "C++ matmul_optimized": [],
            "C++ matmul_optimized_hw": [],
            "NumPy mm": [],
            "Mojo Parallel": [],
            "Mojo Optimized": [],
            "Mojo Tiled": [],
        }

        print("\n" + "-" * 60)
        print(f"Parallel sweep with {threads} thread(s) / worker(s)")
        print(
            f"{'Size':<10} {'C++ opt':<15} {'C++ opt_hw':<15}"
            f" {'NumPy mm':<15} {'Mojo Parallel':<18} {'Mojo Opt':<15} {'Mojo Tiled':<15}"
        )

        for N in SIZES:
            print(f"Running threaded benchmarks for N={N}...")

            size_limit = THREAD_SIZE_LIMITS.get(threads)
            if size_limit and N > size_limit:
                print(f"Skipping N={N} for {threads}-thread sweep (limit {size_limit}).")
                thread_results[threads]["C++ matmul_optimized"].append(None)
                thread_results[threads]["C++ matmul_optimized_hw"].append(None)
                thread_results[threads]["NumPy mm"].append(None)
                thread_results[threads]["Mojo Parallel"].append(None)
                thread_results[threads]["Mojo Optimized"].append(None)
                thread_results[threads]["Mojo Tiled"].append(None)
                continue

            thread_results[threads]["C++ matmul_optimized"].append(
                run_cpp(N, "matmul_optimized")
            )
            thread_results[threads]["C++ matmul_optimized_hw"].append(
                run_cpp(N, "matmul_optimized_hw")
            )
            thread_results[threads]["NumPy mm"].append(run_numpy_mm(N, threads, cwd=script_dir))
            thread_results[threads]["Mojo Parallel"].append(run_mojo(N, "par", mojo_workers))
            thread_results[threads]["Mojo Optimized"].append(run_mojo(N, "parvec", mojo_workers))
            thread_results[threads]["Mojo Tiled"].append(run_mojo(N, "tiled", mojo_workers))
            #thread_results[threads]["Mojo Built-in mm"].append(run_mojo_builtin_mm(N, MOJO_BUILTIN_ALGO, cwd=script_dir))

            cpp_opt = (
                f"{thread_results[threads]['C++ matmul_optimized'][-1]:.2f}"
                if thread_results[threads]["C++ matmul_optimized"][-1] is not None
                else "N/A"
            )
            cpp_opt_hw = (
                f"{thread_results[threads]['C++ matmul_optimized_hw'][-1]:.2f}"
                if thread_results[threads]["C++ matmul_optimized_hw"][-1] is not None
                else "N/A"
            )
            numpy_mm = f"{thread_results[threads]['NumPy mm'][-1]:.2f}" if thread_results[threads]['NumPy mm'][-1] is not None else "N/A"
            mojo_par = f"{thread_results[threads]['Mojo Parallel'][-1]:.2f}" if thread_results[threads]['Mojo Parallel'][-1] is not None else "N/A"
            mojo_opt = f"{thread_results[threads]['Mojo Optimized'][-1]:.2f}" if thread_results[threads]['Mojo Optimized'][-1] is not None else "N/A"
            mojo_tiled = f"{thread_results[threads]['Mojo Tiled'][-1]:.2f}" if thread_results[threads]['Mojo Tiled'][-1] is not None else "N/A"

            print(
                f"{N:<10} {cpp_opt:<15} {cpp_opt_hw:<15}"
                f" {numpy_mm:<15} {mojo_par:<18} {mojo_opt:<15} {mojo_tiled:<15}"
            )

    # Print summary tables
        print("\nBaseline results (ms):")
        print(
            f"{'Size':<10} {'Py Naive':<15} {'Py NumPy':<15} {'NumPy mm':<15}"
            f" {'C++ naive':<15} {'C++ opt':<15} {'C++ opt_hw':<15}"
            f" {'Mojo Typed':<15} {'Mojo Vectorized':<15}"
        ) 
        for i, N in enumerate(SIZES):
            row = [
                f"{baseline_results['Python Naive'][i]:.2f}" if baseline_results['Python Naive'][i] is not None else "N/A",
                f"{baseline_results['Python NumPy'][i]:.2f}" if baseline_results['Python NumPy'][i] is not None else "N/A",
                f"{baseline_results['NumPy mm'][i]:.2f}" if baseline_results['NumPy mm'][i] is not None else "N/A",
                f"{baseline_results['C++ matmul_naive'][i]:.2f}" if baseline_results['C++ matmul_naive'][i] is not None else "N/A",
                f"{baseline_results['C++ matmul_optimized'][i]:.2f}" if baseline_results['C++ matmul_optimized'][i] is not None else "N/A",
                f"{baseline_results['C++ matmul_optimized_hw'][i]:.2f}" if baseline_results['C++ matmul_optimized_hw'][i] is not None else "N/A",
                f"{baseline_results['Mojo Typed'][i]:.2f}" if baseline_results['Mojo Typed'][i] is not None else "N/A",
                f"{baseline_results['Mojo Vectorized'][i]:.2f}" if baseline_results['Mojo Vectorized'][i] is not None else "N/A",
            ]
            print(
                f"{N:<10} {row[0]:<15} {row[1]:<15} {row[2]:<15} {row[3]:<15}"
                f" {row[4]:<15} {row[5]:<15} {row[6]:<15} {row[7]:<15}"
            )

    for threads in THREAD_SWEEP:
        print("\n" + "=" * 60)
        print(f"Parallel results with {threads} thread(s) / worker(s) (ms):")
        print(
            f"{'Size':<10} {'C++ opt':<15} {'C++ opt_hw':<15}"
            f" {'NumPy mm':<15} {'Mojo Parallel':<18} {'Mojo Opt':<15} {'Mojo Tiled':<15}"
        )
        for i, N in enumerate(SIZES):
            cpp_opt = (
                f"{thread_results[threads]['C++ matmul_optimized'][i]:.2f}"
                if thread_results[threads]["C++ matmul_optimized"][i] is not None
                else "N/A"
            )
            cpp_opt_hw = (
                f"{thread_results[threads]['C++ matmul_optimized_hw'][i]:.2f}"
                if thread_results[threads]["C++ matmul_optimized_hw"][i] is not None
                else "N/A"
            )
            numpy_mm = f"{thread_results[threads]['NumPy mm'][i]:.2f}" if thread_results[threads]['NumPy mm'][i] is not None else "N/A"
            mojo_par = f"{thread_results[threads]['Mojo Parallel'][i]:.2f}" if thread_results[threads]['Mojo Parallel'][i] is not None else "N/A"
            mojo_opt = f"{thread_results[threads]['Mojo Optimized'][i]:.2f}" if thread_results[threads]['Mojo Optimized'][i] is not None else "N/A"
            mojo_tiled = f"{thread_results[threads]['Mojo Tiled'][i]:.2f}" if thread_results[threads]['Mojo Tiled'][i] is not None else "N/A"
            #mojo_builtin = f"{thread_results[threads]['Mojo Built-in mm'][i]:.2f}" if thread_results[threads]['Mojo Built-in mm'][i] is not None else "N/A"

            print(
                f"{N:<10} {cpp_opt:<15} {cpp_opt_hw:<15}"
                f" {numpy_mm:<15} {mojo_par:<18} {mojo_opt:<15} {mojo_tiled:<15}"
            )

    # Plotting
    if plt is None:
        print("Plotting skipped because matplotlib is not available.")
    else:
        results_dir = script_dir / "results"
        by_lang_dir = results_dir / "by-lang"
        by_threads_dir = results_dir / "by-threads"
        speedups_dir = results_dir / "speedups"
        python_baseline_speedups_dir = results_dir / "speedups_vs_python_naive"
        for path in (
            results_dir,
            by_lang_dir,
            by_threads_dir,
            speedups_dir,
            python_baseline_speedups_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

        def categorize_language(label: str) -> str:
            normalized = label.lower()
            if "python" in normalized or "numpy" in normalized:
                return "python"
            if "c++" in normalized or "cpp" in normalized:
                return "cpp"
            if "mojo" in normalized:
                return "mojo"
            return "other"

        def adjust_lightness(color: str, factor: float) -> str:
            if mcolors is None:
                return color
            r, g, b = mcolors.to_rgb(color)
            return mcolors.to_hex((min(1, r * factor), min(1, g * factor), min(1, b * factor)))

        BASE_COLORS = {
            "python": "#1f77b4",
            "cpp": "#2ca02c",
            "mojo": "#ff7f0e",
            "other": "#7f7f7f",
        }

        MARKERS = ["s", "^", "v", "D", "P", "X", "*", "H"]

        def next_style(label: str, lang_counts: dict[str, int]):
            language = categorize_language(label)
            idx = lang_counts.get(language, 0)
            lang_counts[language] = idx + 1

            base_color = BASE_COLORS.get(language, BASE_COLORS["other"])
            shade_factor = 1 + 0.12 * (idx % 4)
            color = adjust_lightness(base_color, shade_factor)
            marker = MARKERS[idx % len(MARKERS)]

            return {"color": color, "marker": marker}

        def format_label(name: str, threads: int | None = None) -> str:
            name = name.replace("matmul_", "").replace("mm", "")
            replacements = {
                "optimized_hw": "optHW",
                "optimized": "opt",
                "Vectorized": "Vec",
                "Parallel": "Par",
                "Optimized": "Opt",
            }
            for old, new in replacements.items():
                name = name.replace(old, new)
            name = " ".join(name.split())
            if threads is not None:
                return f"{name} -t{threads}"
            return name

        def plot_series(series, title, filename, *, ylabel="Time (ms)", yscale="log"):
            """Plot a list of (label, xs, ys) series to a file."""

            plt.figure(figsize=(10, 6))
            plotted = False

            lang_counts: dict[str, int] = {}

            for label, xs, ys in series:
                if not xs or not ys:
                    continue
                style = next_style(label, lang_counts)
                plt.plot(xs, ys, label=label, **style)
                plotted = True

            if not plotted:
                print(f"Skipping plot {filename} (no valid data)")
                plt.close()
                return

            plt.xlabel("Matrix Size (N)")
            plt.ylabel(ylabel)
            plt.title(title)
            plt.legend()
            plt.grid(True)
            if yscale:
                plt.yscale(yscale)
            plt.savefig(filename)
            plt.close()
            print(f"\nPlot saved to {filename}")

        def plot_speedups(series, title, filename):
            """Plot speedup curves (threads vs. speedup) to a file."""

            plt.figure(figsize=(10, 6))
            plotted = False

            lang_counts: dict[str, int] = {}

            for label, xs, ys in series:
                if not xs or not ys:
                    continue
                style = next_style(label, lang_counts)
                plt.plot(xs, ys, label=label, **style)
                plotted = True

            if not plotted:
                print(f"Skipping speedup plot {filename} (no valid data)")
                plt.close()
                return

            plt.xlabel("Number of Threads / Workers")
            plt.ylabel("Speedup vs 1 Thread")
            plt.title(title)
            plt.legend()
            plt.grid(True)
            plt.savefig(filename)
            plt.close()
            print(f"\nSpeedup plot saved to {filename}")

        def collect_valid(points):
            """Return (xs, ys) filtering out None values."""

            valid = [(SIZES[i], t) for i, t in enumerate(points) if t is not None]
            return (tuple(x for x, _ in valid), tuple(y for _, y in valid)) if valid else ((), ())

        def collect_speedups_by_size(label: str, key: str):
            """Return a mapping of matrix size -> (label, threads, speedups)."""

            per_size: dict[int, tuple[str, tuple[int, ...], tuple[float, ...]]] = {}

            for idx, N in enumerate(SIZES):
                thread_time_pairs = [
                    (threads, per_thread[key][idx])
                    for threads, per_thread in sorted(thread_results.items())
                    if per_thread[key][idx] is not None
                ]

                if not thread_time_pairs:
                    continue

                base_entry = next(
                    ((threads, time) for threads, time in thread_time_pairs if threads == 1),
                    None,
                )
                if base_entry is None:
                    print(
                        f"Skipping speedup calculation for {label} at N={N} (no 1-thread baseline)."
                    )
                    continue

                base_time = base_entry[1]
                if base_time is None:
                    continue

                threads: list[int] = []
                speedups: list[float] = []

                for threads_count, time in thread_time_pairs:
                    if time is None:
                        continue
                    threads.append(threads_count)
                    speedups.append(base_time / time)

                per_size[N] = (label, tuple(threads), tuple(speedups))

            return per_size

        def collect_python_speedups(name: str, times):
            """Compute speedup vs. Python naive for each size."""

            python_naive = baseline_results["Python Naive"]
            xs = []
            ys = []

            for idx, time in enumerate(times):
                base = python_naive[idx]
                if base is None or time is None:
                    continue

                xs.append(SIZES[idx])
                ys.append(base / time)

            return (name, tuple(xs), tuple(ys)) if xs else None

        def plot_python_speedup_bar(series, filename, *, target_size: int):
            """Plot a horizontal bar chart for a specific matrix size."""

            entries: list[tuple[str, float]] = []

            for label, xs, ys in series:
                for size, speedup in zip(xs, ys):
                    if size == target_size:
                        entries.append((label, speedup))

            if not entries:
                print(
                    f"Skipping Python naive speedup bar chart for N={target_size} (no entries)"
                )
                return

            entries.sort(key=lambda item: item[1], reverse=True)

            labels, speedups = zip(*entries)
            lang_counts: dict[str, int] = {}
            colors = [next_style(label, lang_counts)["color"] for label in labels]

            plt.figure(figsize=(10, 6))
            y_positions = range(len(labels))
            plt.barh(y_positions, speedups, color=colors)
            plt.yticks(y_positions, labels)
            plt.xlabel(f"Speedup vs Python Naive (N={target_size})")
            plt.title(f"Speedup at N={target_size} vs Python Naive")
            plt.gca().invert_yaxis()
            plt.grid(axis="x", linestyle="--", alpha=0.5)
            plt.tight_layout()
            plt.savefig(filename)
            plt.close()
            print(f"\nSpeedup bar chart saved to {filename}")

        try:
            # Overall plot with every series
            overall_series = []
            for name, times in baseline_results.items():
                xs, ys = collect_valid(times)
                overall_series.append((format_label(f"Baseline - {name}"), xs, ys))

            for threads, per_thread in thread_results.items():
                for name, times in per_thread.items():
                    xs, ys = collect_valid(times)
                    overall_series.append((format_label(name, threads), xs, ys))

            plot_series(overall_series, "Matrix Multiplication Benchmark", results_dir / f"benchmark_results_{time.time()}.png")

            # By-language plots grouped per thread count
            for threads, per_thread in sorted(thread_results.items()):
                python_series = []
                if threads == 1:
                    python_series.append(
                        (format_label("Python Naive", 1),)
                        + collect_valid(baseline_results["Python Naive"])
                    )
                xs, ys = collect_valid(per_thread["NumPy mm"])
                if xs and ys:
                    python_series.append((format_label("NumPy mm", threads), xs, ys))

                plot_series(
                    python_series,
                    f"Python / NumPy Benchmark ({threads} thread(s))",
                    by_lang_dir / f"benchmark_results_python_{threads}t.png",
                )

                cpp_series = []
                if threads == 1:
                    cpp_series.append(
                        (format_label("C++ matmul_naive", 1),)
                        + collect_valid(baseline_results["C++ matmul_naive"])
                    )
                    cpp_series.append(
                        (format_label("C++ matmul_optimized", 1),)
                        + collect_valid(baseline_results["C++ matmul_optimized"])
                    )
                    cpp_series.append(
                        (format_label("C++ matmul_optimized_hw", 1),)
                        + collect_valid(baseline_results["C++ matmul_optimized_hw"])
                    )

                for key in (
                    "C++ matmul_optimized",
                    "C++ matmul_optimized_hw",
                ):
                    xs, ys = collect_valid(per_thread[key])
                    if xs and ys:
                        cpp_series.append((format_label(key, threads), xs, ys))

                plot_series(
                    cpp_series,
                    f"C++ Benchmark ({threads} thread(s))",
                    by_lang_dir / f"benchmark_results_cpp_{threads}t.png",
                )

                mojo_series = []
                if threads == 1:
                    mojo_series.append(
                        (format_label("Mojo Typed", 1),)
                        + collect_valid(baseline_results["Mojo Typed"])
                    )
                    mojo_series.append(
                        (format_label("Mojo Vectorized", 1),)
                        + collect_valid(baseline_results["Mojo Vectorized"])
                    )


                mojo_series.extend(
                    (
                        format_label(label, threads),
                        *collect_valid(per_thread[key]),
                    )
                    for key, label in (
                        ("Mojo Parallel", "Mojo Parallel"),
                        ("Mojo Optimized", "Mojo Optimized"),
                        ("Mojo Tiled", "Mojo Tiled"),
                    )
                )

                plot_series(
                    mojo_series,
                    f"Mojo Benchmark ({threads} thread(s))",
                    by_lang_dir / f"benchmark_results_mojo_{threads}t.png",
                )

            # By-thread plots
            baseline_series = [
                (format_label("Python Naive"),) + collect_valid(baseline_results["Python Naive"]),
                (format_label("Python NumPy"),) + collect_valid(baseline_results["Python NumPy"]),
                (format_label("NumPy mm"),) + collect_valid(baseline_results["NumPy mm"]),
                (format_label("C++ matmul_naive"),) + collect_valid(baseline_results["C++ matmul_naive"]),
                (format_label("C++ matmul_optimized"),)
                + collect_valid(baseline_results["C++ matmul_optimized"]),
                (format_label("C++ matmul_optimized_hw"),)
                + collect_valid(baseline_results["C++ matmul_optimized_hw"]),
                (format_label("Mojo Typed"),) + collect_valid(baseline_results["Mojo Typed"]),
                (format_label("Mojo Vectorized"),) + collect_valid(baseline_results["Mojo Vectorized"]),
            ]
            plot_series(baseline_series, "Baseline (single-thread)", by_threads_dir / "benchmark_results_baseline.png")

            for threads, per_thread in thread_results.items():
                thread_series = []
                for name, times in per_thread.items():
                    xs, ys = collect_valid(times)
                    thread_series.append((format_label(name), xs, ys))

                plot_series(
                    thread_series,
                    f"Benchmarks with {threads} thread(s) / worker(s)",
                    by_threads_dir / f"benchmark_results_{threads}t_{time.time()}.png",
                )

            # Speedup plots by language (one per size)
            speedup_groups: dict[str, dict[int, list[tuple[str, tuple[int, ...], tuple[float, ...]]]]] = {
                "python": {},
                "cpp": {},
                "mojo": {},
            }

            def merge_speedups(target: dict[int, list], source: dict[int, tuple[str, tuple[int, ...], tuple[float, ...]]]):
                for size, payload in source.items():
                    target.setdefault(size, []).append(payload)

            merge_speedups(speedup_groups["python"], collect_speedups_by_size("NumPy mm", "NumPy mm"))

            merge_speedups(
                speedup_groups["cpp"],
                collect_speedups_by_size("C++ matmul_optimized", "C++ matmul_optimized"),
            )
            merge_speedups(
                speedup_groups["cpp"],
                collect_speedups_by_size("C++ matmul_optimized_hw", "C++ matmul_optimized_hw"),
            )

            merge_speedups(
                speedup_groups["mojo"],
                collect_speedups_by_size("Mojo Parallel", "Mojo Parallel"),
            )
            merge_speedups(
                speedup_groups["mojo"],
                collect_speedups_by_size("Mojo Optimized", "Mojo Optimized"),
            )
            merge_speedups(
                speedup_groups["mojo"],
                collect_speedups_by_size("Mojo Tiled", "Mojo Tiled"),
            )


            for lang, per_size in speedup_groups.items():
                for size, series in sorted(per_size.items()):
                    plot_speedups(
                        series,
                        f"{lang.title()} Speedup by Threads (N={size})",
                        speedups_dir / f"speedup_{lang}_{size}_{time.time()}.png",
                    )

            # Speedups vs. single-thread Python naive
            python_speedup_series = []

            def add_python_speedups(label: str, values):
                series = collect_python_speedups(label, values)
                if series:
                    python_speedup_series.append(series)

            add_python_speedups(format_label("Python NumPy"), baseline_results["Python NumPy"])
            add_python_speedups(format_label("NumPy mm", 1), baseline_results["NumPy mm"])
            add_python_speedups(format_label("C++ matmul_naive", 1), baseline_results["C++ matmul_naive"])
            add_python_speedups(
                format_label("C++ matmul_optimized", 1),
                baseline_results["C++ matmul_optimized"],
            )
            add_python_speedups(
                format_label("C++ matmul_optimized_hw", 1),
                baseline_results["C++ matmul_optimized_hw"],
            )
            add_python_speedups(format_label("Mojo Typed", 1), baseline_results["Mojo Typed"])
            add_python_speedups(format_label("Mojo Vectorized", 1), baseline_results["Mojo Vectorized"])


            for threads, per_thread in thread_results.items():
                for key, label in (
                    ("NumPy mm", "NumPy mm"),
                    ("C++ matmul_optimized", "C++ matmul_optimized"),
                    ("C++ matmul_optimized_hw", "C++ matmul_optimized_hw"),
                    ("Mojo Parallel", "Mojo Parallel"),
                    ("Mojo Optimized", "Mojo Optimized"),
                    ("Mojo Tiled", "Mojo Tiled"),

                ):
                    add_python_speedups(format_label(label, threads), per_thread[key])

            for size in (256, 512, 1024, 2048, 4096):
                plot_python_speedup_bar(
                    python_speedup_series,
                    python_baseline_speedups_dir
                    / f"speedup_vs_python_naive_{size}_{time.time()}.png",
                    target_size=size,
                )
        except Exception as e:
            print(f"Plotting failed: {e}")

if __name__ == "__main__":
    main()
