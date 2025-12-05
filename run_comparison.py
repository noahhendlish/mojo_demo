import subprocess
import time
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
#assumes mojo is in PATH
def run_command(command):
    try:
        # Use shell=True to pick up PATH from shell environment if possible
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        return result.stdout.strip()
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {command}")
        print(e.stderr)
        return None

def benchmark_numpy(N):
    print(f"Running NumPy matmul (N={N})...")
    A = np.random.rand(N, N).astype(np.float32)
    B = np.random.rand(N, N).astype(np.float32)
    
    start_time = time.perf_counter()
    C = np.dot(A, B)
    end_time = time.perf_counter()
    
    duration_ms = (end_time - start_time) * 1000
    print(f"NumPy time: {duration_ms:.2f} ms")
    return duration_ms

def benchmark_cpp(N, threads):
    print(f"Running C++ OpenMP matmul (N={N}, threads={threads})...")
    os.environ["OMP_NUM_THREADS"] = str(threads)
    
    # Check if executable exists, if not try to compile
    if not os.path.exists("./matmul_cpp"):
        print("Compiling matmul.cpp...")
        # Use clang++ with libomp flags for macOS
        compile_cmd = "clang++ -O3 -Xpreprocessor -fopenmp -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -lomp matmul.cpp -o matmul_cpp"
        if run_command(compile_cmd) is None:
            print("Failed to compile C++ benchmark.")
            return None

    output = run_command(f"./matmul_cpp -n {N} -t {threads} -m optimized")
    if output:
        try:
            duration_ms = float(output)
            print(f"C++ OpenMP time: {duration_ms:.2f} ms")
            return duration_ms
        except ValueError:
            print(f"Invalid output from C++ benchmark: {output}")
            return None
    return None

def benchmark_mojo(N, algo_type, threads):
    print(f"Running Mojo {algo_type} matmul (N={N}, threads={threads})...")
    # Run mojo using conda run to ensure environment is set up correctly
    conda_cmd = "/opt/miniconda3/bin/conda run -n mm mojo"
    if not os.path.exists("/opt/miniconda3/bin/conda"):
        conda_cmd = "conda run -n mm mojo"
    output = run_command(f"{conda_cmd} matmul.mojo {N} {algo_type} {threads}")
    if output:
        try:
            lines = output.splitlines()
            # The last line should be the timing
            duration_ms = float(lines[-1])
            print(f"Mojo {algo_type} time: {duration_ms:.2f} ms")
            return duration_ms
        except ValueError:
            print(f"Invalid output from Mojo benchmark: {output}")
            # Print full output for debugging
            print(output)
            return None
    return None

def main():
    # Defaults
    N = 8192
    threads = 8

    # Parse args
    if len(sys.argv) > 1:
        try:
            N = int(sys.argv[1])
        except ValueError:
            print("Invalid N, using default.")
    if len(sys.argv) > 2:
        try:
            threads = int(sys.argv[2])
        except ValueError:
            print("Invalid threads, using default.")

    print(f"--- Benchmarking Matrix Multiplication (N={N}, Threads={threads}) ---")
    
    results = {}
    
    # 1. NumPy
    results['NumPy'] = benchmark_numpy(N)
    
    # 2. C++ OpenMP
    results['C++ OpenMP'] = benchmark_cpp(N, threads)
    
    # 3. Mojo Optimized (Vector + Parallel)
    results['Mojo Optimized'] = benchmark_mojo(N, "parvec", threads)
    
    # 4. Mojo Tiled (Vector + Parallel + Tiled)
    results['Mojo Tiled'] = benchmark_mojo(N, "tiled", threads)
    
    print("\n--- Summary ---")
    print(f"{'Implementation':<20} | {'Time (ms)':<15} | {'GFLOPs':<15}")
    print("-" * 56)
    
    flops = 2.0 * N * N * N
    
    names = []
    gflops_list = []
    
    for name, duration in results.items():
        if duration is not None:
            gflops = (flops / (duration / 1000.0)) / 1e9
            print(f"{name:<20} | {duration:<15.2f} | {gflops:<15.2f}")
            names.append(name)
            gflops_list.append(gflops)
        else:
            print(f"{name:<20} | {'Failed':<15} | {'-':<15}")
            names.append(name)
            gflops_list.append(0)

    # Plotting
    try:
        plt.figure(figsize=(10, 6))
        bars = plt.bar(names, gflops_list, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        plt.xlabel('Implementation')
        plt.ylabel('Performance (GFLOPS)')
        plt.title(f'Matrix Multiplication Performance (N={N}, Threads={threads})')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        # Add value labels on top of bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                     f'{height:.2f}',
                     ha='center', va='bottom')
        path_name = f'results/run_comparison_m{N}_t{threads}_{time.time()}.png'
        plt.savefig(path_name)
        print(f"\nSaved plot to {path_name}")
    except Exception as e:
        print(f"\nError plotting results: {e}")

if __name__ == "__main__":
    main()
