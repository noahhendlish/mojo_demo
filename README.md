# Matrix Multiplication Walkthrough & Demo
This is a demo of matmul using [Modular's](https://www.modular.com)
pythonic systems language, [Mojo](https://www.modular.com/mojo).

## To use this walkthrough:
- Ensure you have a C++ compiler with OpenMP support (e.g. clang++)
- Download [Pixi](https://pixi.sh/latest/installation/)
- Use Pixi to get Mojo (stable), Python, NumPy, matplotlib:
`pixi install`
- run `pixi shell` to activate pixi env (similar to conda activate)
- run `python run_benchmarks.py` for lots of benchmarks!

*This demo was optimized to run on a Mac M1 Max Chip.*

This mirrors the live demo sequence: start from a pure-Python baseline, move into Mojo with explicit types, layer on SIMD vectorization, scale out with parallelism, and finish with tiled + autotuned kernels.
The same steps are compared against an optimized C++ implementation across multiple thread counts.
1. **Baseline (Python, 3 nested loops)** — `matmul_python.py::matmul_naive`.
2. **Mojo function + types** — `matmul.mojo::matmul_naive` (exposed as the `typed` option) uses the same loop order but runs fully compiled.
3. **Vectorization (SIMD)** — `matmul.mojo::matmul_vectorized` shows the `vectorize` decorator over the inner loop.
4. **Parallelization** — `matmul.mojo::matmul_parallel` demonstrates the `parallelize` helper to fan rows across workers.
5. **Tiling & autotuning** — `matmul.mojo::matmul_tiled_parallel` first picks a tile size via `autotune_tile_size`, then executes the tiled SIMD+parallel kernel.
6. **Compare across languages & threads** — `run_benchmarks.py` exercises Python, Mojo (all stages), and C++ (naive + OpenMP tiled) at 1, 2, 4, and 8 threads/workers.

## Running the Benchmarks
1. From the repo root, enter the benchmark directory:
   ```bash
   cd matmul_benchmarks
   ```
2. Ensure Python deps (NumPy + optional matplotlib) are installed. If Mojo is missing, the script will skip Mojo runs but still print comparisons.
3. Run the sweep:
   ```bash
   python3 run_benchmarks.py
   ```
   - C++ is rebuilt in optimized OpenMP mode before timings.
   - Thread counts sweep 1, 2, 4, 8, and 16 (oversubscribing if the host has fewer cores to satisfy the demo request).
   - Environment override: set `MOJO_NUM_WORKERS=<N>` to pin Mojo worker counts if desired.
   - Set `FAST_DEMO=1` to skip the largest size (4096) during the sweeps so the walkthrough finishes quickly; omit it to time every size/thread combination.
4. Check `benchmark_results.png` for the combined plot (created when matplotlib is available).

## Mapping Results to the Steps
- The **baseline table** printed first shows Python naive/NumPy, single-thread C++ naive, and Mojo typed/vectorized (1 worker), so the SIMD step is isolated from parallel speedups.
- Each **parallel sweep table** lists C++ optimized (OpenMP), Mojo parallel (rows split, scalar math), Mojo optimized (vectorized + parallel), and Mojo tiled (autotuned tile size). The same five matrix sizes are used: 256, 512, 1024, 2048, and 4096.
- The Mojo command-line entry points match the step names: `typed`, `vectorized`, `parallel`, `optimized`, and `tiled` (plus `naive` for parity with Python).

## Running Individual Scripts
You can also run the benchmarks individually for more granular control or testing.

### Python
```bash
python matmul_python.py <N> --type <naive|numpy>
```
Example: `python matmul_python.py 1024 --type numpy`

### Mojo
```bash
mojo matmul.mojo <N> <type> [num_workers]
```
- **Types**: `naive`, `typed`, `vec`, `par`, `parvec`, `tiled`
- **num_workers**: Optional, defaults to N (max parallelism)

Example: `mojo matmul.mojo 2048 tiled 8`

### C++
First, compile the C++ code:
```bash
clang++ -O3 -lomp matmul.cpp -o matmul_cpp
```
Then run the executable:
```bash
./matmul_cpp -n <N> -t <threads> -m <mode>
```
- **mode**: `naive`, `optimized`, `optimized_hw`

Example: `./matmul_cpp -n 1024 -t 8 -m optimized`

### Comparison Script
To run a quick comparison between NumPy, C++ OpenMP, and Mojo:
```bash
python run_comparison.py [N] [threads]
```
- **N**: Matrix size (default: 8192)
- **threads**: Number of threads (default: 8)

Example: `python run_comparison.py 4096 8`

## Relevant Files
- `matmul.mojo` — contains all Mojo kernels and the autotuning helper used in the demo.
- `matmul_python.py` — pure Python baseline and NumPy reference.
- `matmul.cpp` + `Makefile` — C++ naive and tiled OpenMP implementation, built with `-O3 -fopenmp -march=native`.
- `run_benchmarks.py` — orchestrates compilation, step-by-step timings, thread sweeps, and plotting.
