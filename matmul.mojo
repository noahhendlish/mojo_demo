import benchmark
from memory import memset_zero, UnsafePointer, alloc
import random
import sys
from time import perf_counter_ns
from random import rand
from algorithm import vectorize, parallelize, tile

# Matrix struct
struct Matrix:
    """
     A simple Matrix struct wrapping an UnsafePointer.
    """
    var data: UnsafePointer[Float32, MutAnyOrigin]
    var rows: Int
    var cols: Int
    var stride: Int
    # Constructor to allocate and initialize the matrix
    fn __init__(out self, rows: Int, cols: Int):
        """
            Initializes the matrix with random values.
            Args:
                rows: Number of rows.
                cols: Number of columns.
        """
        self.rows = rows
        self.cols = cols
        # Pad columns to be a multiple of the SIMD vector width
        alias simd_width = 4 # 4 * 32-bit lanes = 128-bit SSE -> 4 elements per vector for my CPU
        self.stride = (cols + simd_width - 1) // simd_width * simd_width
        self.data = alloc[Float32](rows * self.stride)
        rand(self.data, rows * self.stride)

    # Destructor to free memory
    fn __del__(deinit self):
        """Frees the allocated memory."""
        self.data.free()

    #set all elements to zero
    fn zero(mut self):
        """Sets all elements of the matrix to zero."""
        memset_zero(self.data, self.rows * self.stride)

    # Getters and setters
    fn __getitem__(self, y: Int, x: Int) -> Float32:
        """Gets the element at (y, x)."""
        return self.data.load(y * self.stride + x)
    fn __setitem__(mut self, y: Int, x: Int, val: Float32):
        """Sets the element at (y, x)."""
        self.data.store(y * self.stride + x, val)

    # Load and store SIMD vectors
    fn load[num_elmts: Int](self, y: Int, x: Int) -> SIMD[DType.float32, num_elmts]:
        """Loads a SIMD vector from the matrix at (y, x)."""
        return self.data.load[width=num_elmts](y * self.stride + x)
    fn store[num_elmts: Int](mut self, y: Int, x: Int, val: SIMD[DType.float32, num_elmts]):
        """Stores a SIMD vector to the matrix at (y, x)."""
        self.data.store[width=num_elmts](y * self.stride + x, val)

alias TILE_SIZE = 64  #same as constants in C++
############################################################
# Step 2: same triple-loop logic as Python 
# Step but statically
# "Mojo fn + Types" step.
fn matmul_naive(mut C: Matrix, A: Matrix, B: Matrix):
    """
    Performs naive matrix multiplication using a triple nested loop.
    Args:
        C: The output matrix.
        A: The first input matrix.
        B: The second input matrix.
    """
    for m in range(C.rows):
        for k in range(A.cols):
            var a = A[m, k]
            for n in range(C.cols):
                C[m, n] += a * B[k, n]

# Step 3: add SIMD vectorization to accelerate the innermost accumulation across contiguous columns:
# generates machine code that processes 8 floating-point numbers simultaneously in a single CPU instruction, rather than processing them one by one
##
#number of elements
alias num_elmts = 8 # 8 * 32-bit lanes = 256-bit AVX2 -> 8 elements per vector
fn matmul_vectorized(mut C: Matrix, A: Matrix, B: Matrix):
    """
        Performs matrix multiplication with SIMD vectorization on the inner loop.
        Args:
            C: The output matrix.
            A: The first input matrix.
            B: The second input matrix.
    """
    for m in range(C.rows):
        for k in range(A.cols):
            var a = A[m, k]
            @parameter # enabling compile-time code execution and optimization. 
            fn dot[vl: Int](n: Int): #defines a kernel for each of vl values
                C.store(m, n, C.load[vl](m, n) + a * B.load[vl](k, n))

            #basically unrolled version of the vectorize call:
            #for i in range(0, C.cols, num_elmts):
                #dot[num_elmts](i)

            #use built-in vectorize function instead.
            vectorize[dot, num_elmts](C.cols)

# Step 4: parallelize the row work across workers. This keeps
# scalar math but uses multiple cores.
fn matmul_parallel(mut C: Matrix, A: Matrix, B: Matrix, num_workers: Int):
    """
        Performs matrix multiplication parallelizing the outer loop across workers.
        Args:
            C: The output matrix.
            A: The first input matrix.
            B: The second input matrix.
            num_workers: The number of worker threads to use.
    """
    var rows_per_worker = C.rows // num_workers + (1 if C.rows % num_workers != 0 else 0)

    @parameter # enabling compile-time code execution and optimization. 
    fn calc_worker(worker_id: Int):
        var start_row = worker_id * rows_per_worker
        var end_row = min(start_row + rows_per_worker, C.rows)
        for m in range(start_row, end_row):
            for k in range(A.cols):
                var a = A[m, k]
                for n in range(C.cols):
                    C[m, n] += a * B[k, n]
    #similar simplicity to openmp:
    parallelize[calc_worker](num_workers, num_workers)

# Step 5: combine SIMD + parallelization
#** Tiling uses a small autotuning pass to pick from a few reasonable tile sizes per run (this isnt effecient for small matrices
# but can help for larger ones).
fn matmul_parallel_vectorized(mut C: Matrix, A: Matrix, B: Matrix, num_workers: Int):
    """
        Performs matrix multiplication using both parallelization and vectorization.
        Args:
            C: The output matrix.
            A: The first input matrix.
            B: The second input matrix.
            num_workers: The number of worker threads to use.
    """
    var rows_per_worker = C.rows // num_workers + (1 if C.rows % num_workers != 0 else 0)
    @parameter # enabling compile-time code execution and optimization. 
    fn calc_worker(worker_id: Int):
        var start_row = worker_id * rows_per_worker
        var end_row = min(start_row + rows_per_worker, C.rows)
        for m in range(start_row, end_row):
            for k in range(A.cols):
                var a = A[m, k]
                @parameter # enabling compile-time code execution and optimization
                fn dot[vl: Int](n: Int):
                    C.store(m, n, C.load[vl](m, n) + a * B.load[vl](k, n))
                vectorize[dot, num_elmts](C.cols)
    #+parallelization
    parallelize[calc_worker](num_workers, num_workers)

# autotune API was not working so hardcoded tile size to 64 for demo purposes
# Step 6: Tiled matrix multiplication with parallelization and vectorization
fn matmul_tiled[tile_size: Int](mut C: Matrix, A: Matrix, B: Matrix, num_workers: Int):
    """
    Performs tiled, parallel, and vectorized matrix multiplication using algorithm.tile.
    """
    var num_tiles_m = C.rows // tile_size + (1 if C.rows % tile_size != 0 else 0)
    var tiles_per_worker = num_tiles_m // num_workers + (1 if num_tiles_m % num_workers != 0 else 0)
    # Tile over M, N, and K dimensions
    @parameter
    fn calc_worker(worker_id: Int):
        var start_tile = worker_id * tiles_per_worker
        var end_tile = min(start_tile + tiles_per_worker, num_tiles_m)
        var start_row = start_tile * tile_size
        var end_row = min(end_tile * tile_size, C.rows)
        @parameter
        fn tile_m[m_tile_size: Int](m_start: Int):
            @parameter
            fn tile_n[n_tile_size: Int](n_start: Int):
                @parameter
                fn tile_k[k_tile_size: Int](k_start: Int):
                    for m in range(m_start, m_start + m_tile_size):
                        for k in range(k_start, k_start + k_tile_size):
                            var a = A[m, k]
                            @parameter
                            fn dot[vl: Int](n_offset: Int):
                                var n = n_start + n_offset
                                C.store(m, n, C.load[vl](m, n) + a * B.load[vl](k, n))
                            vectorize[dot, num_elmts](n_tile_size)

                tile[tile_k, VariadicList(tile_size)](0, A.cols)
            #* can use variadic list to pass tile size (since all tiles are same size here)
            tile[tile_n, VariadicList(tile_size)](0, C.cols)
        tile[tile_m, VariadicList(tile_size)](start_row, end_row)
    parallelize[calc_worker](num_workers, num_workers)

fn min(a: Int, b: Int) -> Int:
    """Returns the smaller of two integers."""
    return a if a < b else b

fn main():
    """
    Main entry point for the benchmark.
    Parses command line arguments and runs the specified matrix multiplication kernel.
    """
    var args = sys.argv()
    if len(args) < 3:
        print("Usage: mojo matmul.mojo <N> <type> [num_workers]")
        print("Types: naive, typed, vectorized, parallel, parvec, tiled")
        return
    try:
        var N = atol(args[1])
        var algo_type = args[2]
        var num_workers = 0
        if len(args) > 3:
            num_workers = atol(args[3])
        # Default to N (max parallelism) if not specified or 0
        if num_workers == 0:
            num_workers = N
        var A = Matrix(N, N)
        var B = Matrix(N, N)
        var C = Matrix(N, N)
        C.zero()

        var start = perf_counter_ns()
        if algo_type == "naive" or algo_type == "typed":
            matmul_naive(C, A, B)
        elif algo_type == "vec":
            matmul_vectorized(C, A, B)
        elif algo_type == "par":
            matmul_parallel(C, A, B, num_workers)
        elif algo_type == "parvec":
            matmul_parallel_vectorized(C, A, B, num_workers)
        elif algo_type == "tiled":
            matmul_tiled[TILE_SIZE](C, A, B, num_workers)
        else:
            print("Unknown type")
            return
        var end = perf_counter_ns()
        # Convert ns to ms
        print((end - start) / 1e6)
    except:
        print("Error parsing args")

##
#https://github.com/Mojo-Numerics-and-Algorithms-group/NuMojo -- NuMojo has a collection of Mojo kernels for matrix operations but couldnt get them to run on latest version of mojo

#https://docs.modular.com/mojo/manual/layout/tensors/
#another cool feature, I didnt have time to fully explore

#https://docs.modular.com/max/develop/build-custom-ops/
#https://docs.modular.com/mojo/stdlib/algorithm/functional/tile/
# create struct to hold matrix data and provide access methods (getters/setters, load/store SIMD vectors)
##