// Auto-generated single-file CUDA program merged from local headers, sources, and test entry point.
// Source directory: CUDA_245

// ===== Begin inlined file: include\cuda_helpers.h =====
#ifndef CUDA_HELPERS_H
#define CUDA_HELPERS_H

#include <iostream>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <hiprand/hiprand.h>

#ifndef CUDA_CHECK
#define CUDA_CHECK(err)                                                        \
  do {                                                                         \
    hipError_t err_ = (err);                                                  \
    if (err_ != hipSuccess) {                                                 \
      std::cout << "CUDA error " << err_ << " at " << __FILE__ << ":"          \
                << __LINE__ << std::endl;                                      \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)
#endif

#ifndef CURAND_CHECK
#define CURAND_CHECK(err)                                                      \
  do {                                                                         \
    hiprandStatus_t err_ = (err);                                               \
    if (err_ != HIPRAND_STATUS_SUCCESS) {                                       \
      std::cout << "hiprand error " << err_ << " at " << __FILE__ << ":"        \
                << __LINE__ << std::endl;                                      \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)
#endif

#endif // CUDA_HELPERS_H
// ===== End inlined file: include\cuda_helpers.h =====

// ===== Begin inlined file: include\generate_scrambled_sobol64_normal.h =====
#ifndef GENERATE_SCRAMBLED_SOBOL64_NORMAL_H
#define GENERATE_SCRAMBLED_SOBOL64_NORMAL_H

#include <vector>


void generate_scrambled_sobol64_normal(int n, double mean, double stddev,
                                       unsigned long long offset,
                                       hiprandOrdering_t order,
                                       std::vector<double>& h_data);

#endif // GENERATE_SCRAMBLED_SOBOL64_NORMAL_H
// ===== End inlined file: include\generate_scrambled_sobol64_normal.h =====

// ===== Begin inlined file: solution.cu =====

void generate_scrambled_sobol64_normal(int n, double mean, double stddev,
                                       unsigned long long offset,
                                       hiprandOrdering_t order,
                                       std::vector<double> &h_data) {
  hiprandGenerator_t gen;

  CURAND_CHECK(
      hiprandCreateGeneratorHost(&gen, HIPRAND_RNG_QUASI_SCRAMBLED_SOBOL64));

  CURAND_CHECK(hiprandSetGeneratorOffset(gen, offset));

  CURAND_CHECK(hiprandSetGeneratorOrdering(gen, order));

  CURAND_CHECK(hiprandGenerateNormalDouble(gen, h_data.data(), n, mean, stddev));

  CURAND_CHECK(hiprandDestroyGenerator(gen));
}
// ===== End inlined file: solution.cu =====

// ===== Begin inlined file: test/test_main.cu =====
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <vector>


#include <nvtx3/nvToolsExt.h>

void run_benchmark() {
  const int n = 2000000;
  const double mean = 0.0;
  const double stddev = 1.0;
  const unsigned long long offset = 0ULL;
  hiprandOrdering_t order = HIPRAND_ORDERING_QUASI_DEFAULT;

  std::vector<double> h_data(n, 0);

  const int warmup_iters = 3;
  const int timed_iters = 100;

  for (int i = 0; i < warmup_iters; ++i) {
    generate_scrambled_sobol64_normal(n, mean, stddev, offset, order, h_data);
  }

  nvtxRangePushA("bench_region");
  for (int i = 0; i < timed_iters; ++i) {
    generate_scrambled_sobol64_normal(n, mean, stddev, offset, order, h_data);
  }
  hipDeviceSynchronize();
  nvtxRangePop();
}

int main(int argc, char* argv[]) {
  if (argc > 1 && std::strcmp(argv[1], "--perf") == 0) {
    run_benchmark();
    return 0;
  }
auto test_generate_scrambled_sobol64_normal = []() {
  const int n = 10;
  const double mean = 1.0;
  const double stddev = 2.0;
  const unsigned long long offset = 0ULL;
  hiprandOrdering_t order = HIPRAND_ORDERING_QUASI_DEFAULT;

  std::vector<double> h_data_host(n, 0);
  std::vector<double> h_data_device(n, 0);

  generate_scrambled_sobol64_normal(n, mean, stddev, offset, order,
                                    h_data_host);

  // Generate reference results
  {
    hipStream_t stream = NULL;
    hiprandGenerator_t gen = NULL;
    CUDA_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    double *d_data = nullptr;

    CUDA_CHECK(hipMalloc(reinterpret_cast<void **>(&d_data),
                          sizeof(double) * h_data_device.size()));
    CURAND_CHECK(
        hiprandCreateGenerator(&gen, HIPRAND_RNG_QUASI_SCRAMBLED_SOBOL64));
    CURAND_CHECK(hiprandSetStream(gen, stream));
    CURAND_CHECK(hiprandSetGeneratorOffset(gen, offset));
    CURAND_CHECK(hiprandSetGeneratorOrdering(gen, order));
    CURAND_CHECK(hiprandGenerateNormalDouble(gen, d_data, h_data_device.size(),
                                            mean, stddev));
    CUDA_CHECK(hipMemcpyAsync(h_data_device.data(), d_data,
                               sizeof(double) * h_data_device.size(),
                               hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipStreamSynchronize(stream));
    CUDA_CHECK(hipFree(d_data));
    CURAND_CHECK(hiprandDestroyGenerator(gen));
    CUDA_CHECK(hipStreamDestroy(stream));
  }

  // Compare results
  std::cout << "\nComparison between generate_scrambled_sobol64_normal and "
               "run_on_device results:"
            << std::endl;
  const float tolerance = 1e-3f;

  for (int i = 0; i < n; ++i) {
    double diff = std::abs(h_data_host[i] - h_data_device[i]);
    std::cout << "Index " << i
              << ": generate_scrambled_sobol64_normal=" << std::fixed
              << std::setprecision(6) << h_data_host[i]
              << ", run_on_device=" << h_data_device[i] << ", Diff=" << diff
              << std::endl;
    if (diff > tolerance) {
      std::cout << "Test failed: result mismatch at index " << i << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  std::cout << "Test passed!" << std::endl;
};

test_generate_scrambled_sobol64_normal();

}
// ===== End inlined file: test/test_main.cu =====

