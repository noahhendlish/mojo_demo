import sys
import time
import numpy as np
import argparse

#baseline: naive python implementation of mm
def matmul_naive(N):
    A = np.random.rand(N, N).astype(np.float32)
    B = np.random.rand(N, N).astype(np.float32)
    C = np.zeros((N, N), dtype=np.float32)
    start = time.time()
    for i in range(N):
        for j in range(N):
            for k in range(N):
                C[i, j] += A[i, k] * B[k, j]
    end = time.time()
    return (end - start) * 1000  # ms



#use numpy for benchmarking (since it uses an optimized BLAS library under the hood)
def matmul_numpy(N):
    A = np.random.rand(N, N).astype(np.float32)
    B = np.random.rand(N, N).astype(np.float32)
    start = time.time()
    C = np.matmul(A, B)
    end = time.time()
    return (end - start) * 1000 # ms

# Run the benchmark, input
# N: Matrix size
# --type: "naive" or "numpy"
# e.g., python matmul_python.py 1024 --type naive
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("N", type=int, help="Matrix size")
    parser.add_argument("--type", choices=["naive", "np", "numpy", "optimized"], required=True)
    args = parser.parse_args()
    if args.type == "naive":
        # Limit N for naive python because it's too slow
        if args.N > 5000:
            print(f"Skipping Python Naive for N={args.N} (too slow)")
            print("0.0") # Return 0 to indicate skip/timeout
            sys.exit(0)
        duration = matmul_naive(args.N)
    else:
        duration = matmul_numpy(args.N)
    print(f"{duration:.4f}")
