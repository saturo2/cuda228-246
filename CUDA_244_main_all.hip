// Auto-generated single-file CUDA program merged from local headers, sources, and test entry point.
// Source directory: CUDA_244

// ===== Begin inlined file: include\contract.h =====
#ifndef CONTRACT_H
#define CONTRACT_H

#include <vector>
#include <hiprand/hiprand.h>

void generate_scrambled_sobol64_lognormal(int n, double mean, double stddev,
                                          unsigned long long offset,
                                          hiprandOrdering_t order,
                                          std::vector<double> &h_data);

#endif // CONTRACT_H
// ===== End inlined file: include\contract.h =====

// ===== Begin inlined file: include\error_check.h =====
#ifndef ERROR_CHECK_H
#define ERROR_CHECK_H

#include <iostream>
#include <cstdlib>
#include <hip/hip_runtime.h>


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

#endif // ERROR_CHECK_H
// ===== End inlined file: include\error_check.h =====

// ===== Begin inlined file: solution.cu =====

void generate_scrambled_sobol64_lognormal(int n, double mean, double stddev,
                                          unsigned long long offset,
                                          hiprandOrdering_t order,
                                          std::vector<double> &h_data) {
  hiprandGenerator_t gen;

  CURAND_CHECK(
      hiprandCreateGeneratorHost(&gen, HIPRAND_RNG_QUASI_SCRAMBLED_SOBOL64));

  CURAND_CHECK(hiprandSetGeneratorOffset(gen, offset));

  CURAND_CHECK(hiprandSetGeneratorOrdering(gen, order));

  CURAND_CHECK(
      hiprandGenerateLogNormalDouble(gen, h_data.data(), n, mean, stddev));

  CURAND_CHECK(hiprandDestroyGenerator(gen));
}
// ===== End inlined file: solution.cu =====

// ===== Begin inlined file: test/test_main.cu =====
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
  const int n = 10;
  const double mean = 1.0;
  const double stddev = 2.0;
  const unsigned long long offset = 0ULL;
  hiprandOrdering_t order = HIPRAND_ORDERING_QUASI_DEFAULT;

  std::vector<double> h_data_host(n, 0);
  std::vector<double> h_data_device(n, 0);

  generate_scrambled_sobol64_lognormal(n, mean, stddev, offset, order,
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
    CURAND_CHECK(hiprandGenerateLogNormalDouble(
        gen, d_data, h_data_device.size(), mean, stddev));
    CUDA_CHECK(hipMemcpyAsync(h_data_device.data(), d_data,
                               sizeof(double) * h_data_device.size(),
                               hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipStreamSynchronize(stream));
    CUDA_CHECK(hipFree(d_data));
    CURAND_CHECK(hiprandDestroyGenerator(gen));
    CUDA_CHECK(hipStreamDestroy(stream));
  }

  // Compare results
  std::cout << "\nComparison between generate_scrambled_sobol64_lognormal and "
               "run_on_device results:"
            << std::endl;
  const float tolerance = 1e-3f;

  for (int i = 0; i < n; ++i) {
    double diff = std::abs(h_data_host[i] - h_data_device[i]);
    std::cout << "Index " << i
              << ": generate_scrambled_sobol64_lognormal=" << std::fixed
              << std::setprecision(6) << h_data_host[i]
              << ", run_on_device=" << h_data_device[i] << ", Diff=" << diff
              << std::endl;
    if (diff > tolerance) {
      std::cout << "Test failed: result mismatch at index " << i << std::endl;
      std::exit(EXIT_FAILURE);
    }
  }

  std::cout << "Test passed!" << std::endl;
  return 0;
}
// ===== End inlined file: test/test_main.cu =====

