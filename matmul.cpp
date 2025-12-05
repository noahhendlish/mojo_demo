//#include <sys/sysinfo.h>
#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <cstdlib>
#include <algorithm> // Required for std::min
#include <omp.h>
#include <unistd.h> // Required for getopt

// Naive matrix multiplication
void matmul_naive(int N, int t, const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C) {
    #pragma omp parallel for num_threads(t)
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < N; ++k) {
                sum += A[i * N + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}

// Optimized matrix multiplication: Tiling + OpenMP + IKJ Loop Order
void matmul_optimized(int N, const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C) {
    const int BLOCK_SIZE = 32;
    // Initialize C to 0
    std::fill(C.begin(), C.end(), 0.0f);

    #pragma omp parallel for collapse(2)
    for (int i = 0; i < N; i += BLOCK_SIZE) {
        for (int j = 0; j < N; j += BLOCK_SIZE) {
            for (int k = 0; k < N; k += BLOCK_SIZE) {
                // Process block
                for (int ii = i; ii < std::min(i + BLOCK_SIZE, N); ++ii) {
                    for (int kk = k; kk < std::min(k + BLOCK_SIZE, N); ++kk) {
                         float r = A[ii * N + kk];
                         for (int jj = j; jj < std::min(j + BLOCK_SIZE, N); ++jj) {
                             C[ii * N + jj] += r * B[kk * N + jj];
                         }
                    }
                }
            }
        }
    }
}


// Optimal C++ Matrix Multiplication
// Optimizations:
// 1. L2 Cache Tiling (BLOCK_SIZE) to fit working sets in cache.
// 2. Register Blocking (Micro-Kernel) to minimize L1 cache accesses.
// 3. Auto-Vectorization hints (explicit unrolling) for NEON/AVX2.
void matmul_optimized_hw(int N, const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C) {
    // Constants tuned for typical L1/L2 cache sizes
    // BLOCK_SIZE = 64 to 128 is usually the sweet spot for L2
    const int NC = 128; 
    const int KC = 64;
    const int MC = 64;

    // Use OpenMP to parallelize the outer loops
    #pragma omp parallel for collapse(2)
    for (int j = 0; j < N; j += NC) {
        for (int i = 0; i < N; i += MC) {
            // --- L2/L3 Cache Block ---
            // We iterate K in chunks to keep the active panel of A & B in L1/L2
            for (int k = 0; k < N; k += KC) {
                // Boundary checks for the block
                int j_max = std::min(j + NC, N);
                int i_max = std::min(i + MC, N);
                int k_max = std::min(k + KC, N);
                // --- Micro-Kernel (Register Block) ---
                // We compute a 6x16 tile of C (6 rows, 16 columns)
                // This fits perfectly in 32 vector registers (e.g., ARM64 NEON or AVX-512)
                // 6 rows * 4 vectors (16 floats) = 24 registers used for accumulators.
                for (int ii = i; ii < i_max; ii += 6) {
                    for (int jj = j; jj < j_max; jj += 16) {
                        // 1. Initialize 24 Accumulators (Registers)
                        // We use local variables so the compiler maps them to registers.
                        // c[row][vector_chunk]
                        float c00=0, c01=0, c02=0, c03=0;
                        float c10=0, c11=0, c12=0, c13=0;
                        float c20=0, c21=0, c22=0, c23=0;
                        float c30=0, c31=0, c32=0, c33=0;
                        float c40=0, c41=0, c42=0, c43=0;
                        float c50=0, c51=0, c52=0, c53=0;
                        // Load existing C values if we aren't starting from scratch (K>0)
                        // But since we zeroed C outside or assume partial updates, 
                        // simpler to just load current C, accumulate, and store back.
                        // Optimization: load current C values into registers
                        if (ii + 5 < N && jj + 15 < N) {
                             // Fast path: explicit unroll for the kernel
                             // (We use a pointer for cleaner code, compiler optimizes this out)
                            #define LOAD_C(row, off) C[(ii+row)*N + jj+off]
                            c00 = LOAD_C(0,0); c01 = LOAD_C(0,4); c02 = LOAD_C(0,8); c03 = LOAD_C(0,12);
                            c10 = LOAD_C(1,0); c11 = LOAD_C(1,4); c12 = LOAD_C(1,8); c13 = LOAD_C(1,12);
                            c20 = LOAD_C(2,0); c21 = LOAD_C(2,4); c22 = LOAD_C(2,8); c23 = LOAD_C(2,12);
                            c30 = LOAD_C(3,0); c31 = LOAD_C(3,4); c32 = LOAD_C(3,8); c33 = LOAD_C(3,12);
                            c40 = LOAD_C(4,0); c41 = LOAD_C(4,4); c42 = LOAD_C(4,8); c43 = LOAD_C(4,12);
                            c50 = LOAD_C(5,0); c51 = LOAD_C(5,4); c52 = LOAD_C(5,8); c53 = LOAD_C(5,12);

                            for (int kk = k; kk < k_max; ++kk) {
                                 // Broadcast A values (Rank-1 Update)
                                float a0 = A[ii*N + kk];
                                float a1 = A[(ii+1)*N + kk];
                                float a2 = A[(ii+2)*N + kk];
                                float a3 = A[(ii+3)*N + kk];
                                float a4 = A[(ii+4)*N + kk];
                                float a5 = A[(ii+5)*N + kk];

                                 // Vector loads B (contiguous in memory)
                                 // We rely on the compiler to vectorize these operations (Auto-Vectorization)
                                #define CALC(row, val) \
                                    c##row##0 += val * B[kk*N + jj]; \
                                    c##row##1 += val * B[kk*N + jj+4]; \
                                    c##row##2 += val * B[kk*N + jj+8]; \
                                    c##row##3 += val * B[kk*N + jj+12]; 

                                CALC(0, a0);
                                CALC(1, a1);
                                CALC(2, a2);
                                CALC(3, a3);
                                CALC(4, a4);
                                CALC(5, a5);
                            }

                             // Store back to C
                            #define STORE_C(row, off, reg) C[(ii+row)*N + jj+off] = reg

                            STORE_C(0,0,c00); STORE_C(0,4,c01); STORE_C(0,8,c02); STORE_C(0,12,c03);
                            STORE_C(1,0,c10); STORE_C(1,4,c11); STORE_C(1,8,c12); STORE_C(1,12,c13);
                            STORE_C(2,0,c20); STORE_C(2,4,c21); STORE_C(2,8,c22); STORE_C(2,12,c23);
                            STORE_C(3,0,c30); STORE_C(3,4,c31); STORE_C(3,8,c32); STORE_C(3,12,c33);
                            STORE_C(4,0,c40); STORE_C(4,4,c41); STORE_C(4,8,c42); STORE_C(4,12,c43);
                            STORE_C(5,0,c50); STORE_C(5,4,c51); STORE_C(5,8,c52); STORE_C(5,12,c53);
                        } else {
                            // Edge Case Cleanup (Scalar fallback for edges)
                            for (int i_curr = ii; i_curr < std::min(ii+6, i_max); ++i_curr) {
                                for (int j_curr = jj; j_curr < std::min(jj+16, j_max); ++j_curr) {
                                    float acc = C[i_curr*N + j_curr];
                                    for (int kk = k; kk < k_max; ++kk) {
                                        acc += A[i_curr*N + kk] * B[kk*N + j_curr];
                                    }
                                    C[i_curr*N + j_curr] = acc;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

int main(int argc, char* argv[]) {
    int N = 1024; 
    int threads = 8;
    std::string type = "opt";
    int opt;

    if (argc != 7) {
        std::cerr << "Usage: " << argv[0] << " -n <size> -t <threads> -m <naive|opt|opt_hw>" << std::endl;
        std::cerr << "Defaults if not specified are n=1024, t=8, m=opt\n" << std::endl;
    }

    while ((opt = getopt(argc, argv, "n:t:m:")) != -1) {
        switch (opt) {
            case 'n':
                N = std::atoi(optarg);
                break;
            case 't':
                threads = std::atoi(optarg);
                break;
            case 'm':
                type = optarg;
                break;
            default:
                std::cerr << "Unknown option: " << (char)opt << std::endl;
                std::cerr << "Usage: " << argv[0] << " -n <size> -t <threads> -m <naive|opt|opt_hw>" << std::endl;
                return 1;
        }
    }

    // Set number of threads for OpenMP
    omp_set_num_threads(threads);

    // Initialize matrices with random values
    std::vector<float> A(N * N);
    std::vector<float> B(N * N);
    std::vector<float> C(N * N);

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);

    for (int i = 0; i < N * N; ++i) {
        A[i] = dis(gen);
        B[i] = dis(gen);
    }

    auto start = std::chrono::high_resolution_clock::now();
    if (type == "naive") {
        matmul_naive(N, threads, A, B, C);
    } else if (type == "opt" || type == "optimized" || type == "matmul_optimized") {
        matmul_optimized(N, A, B, C);
    } else if (type == "opt_hw" || type == "optimized_hw" || type == "matmul_optimized_hw") {
        matmul_optimized_hw(N, A, B, C);
    } else {
        std::cerr << "Unknown type: " << type << std::endl;
        return 1;
    }
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> duration = end - start;
    std::cout << duration.count() << std::endl;

    return 0;
}
