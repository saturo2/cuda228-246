// Auto-generated single-file CUDA program merged from local headers, sources, and test entry point.
// Source directory: CUDA_246

// ===== Begin inlined file: include\cuda_helpers.h =====
#ifndef CUDA_HELPERS_H
#define CUDA_HELPERS_H

#include <hip/hip_runtime.h>
#include <hiprand/hiprand.h>
#include <iostream>
#include <cstdlib>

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

// ===== Begin inlined file: include\curand_sobol64_poisson.h =====
#ifndef CURAND_SOBOL64_POISSON_H
#define CURAND_SOBOL64_POISSON_H

#include <vector>


void generate_scrambled_sobol64_poisson(int n, double lambda,
                                        unsigned long long offset,
                                        hiprandOrdering_t order,
                                        std::vector<unsigned int> &h_data);

#endif // CURAND_SOBOL64_POISSON_H
// ===== End inlined file: include\curand_sobol64_poisson.h =====

// ===== Begin inlined file: solution.cu =====

void generate_scrambled_sobol64_poisson(int n, double lambda,
                                        unsigned long long offset,
                                        hiprandOrdering_t order,
                                        std::vector<unsigned int> &h_data) {
  hiprandGenerator_t gen;

  CURAND_CHECK(
      hiprandCreateGeneratorHost(&gen, HIPRAND_RNG_QUASI_SCRAMBLED_SOBOL64));

  CURAND_CHECK(hiprandSetGeneratorOffset(gen, offset));

  CURAND_CHECK(hiprandSetGeneratorOrdering(gen, order));

  CURAND_CHECK(hiprandGeneratePoisson(gen, h_data.data(), n, lambda));

  CURAND_CHECK(hiprandDestroyGenerator(gen));
}
// ===== End inlined file: solution.cu =====

// ===== Begin inlined file: test/test_main.cu =====
#include <cmath>
#include <iomanip>
#include <vector>

int main() {
auto test_generate_scrambled_sobol64_poisson = []() {
  const int n = 10;
  const double lambda = 10.0;
  const unsigned long long offset = 0ULL;
  hiprandOrdering_t order = HIPRAND_ORDERING_QUASI_DEFAULT;

  std::vector<unsigned int> h_data_host(n, 0);
  std::vector<unsigned int> h_data_device(n, 0);

  generate_scrambled_sobol64_poisson(n, lambda, offset, order, h_data_host);

  // Generate reference results
  {
    hipStream_t stream = NULL;
    hiprandGenerator_t gen = NULL;
    CUDA_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    unsigned int *d_data = nullptr;

    CUDA_CHECK(hipMalloc(reinterpret_cast<void **>(&d_data),
                          sizeof(unsigned int) * h_data_device.size()));
    CURAND_CHECK(
        hiprandCreateGenerator(&gen, HIPRAND_RNG_QUASI_SCRAMBLED_SOBOL64));
    CURAND_CHECK(hiprandSetStream(gen, stream));
    CURAND_CHECK(hiprandSetGeneratorOffset(gen, offset));
    CURAND_CHECK(hiprandSetGeneratorOrdering(gen, order));
    CURAND_CHECK(
        hiprandGeneratePoisson(gen, d_data, h_data_device.size(), lambda));
    CUDA_CHECK(hipMemcpyAsync(h_data_device.data(), d_data,
                               sizeof(unsigned int) * h_data_device.size(),
                               hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipStreamSynchronize(stream));
    CUDA_CHECK(hipFree(d_data));
    CURAND_CHECK(hiprandDestroyGenerator(gen));
    CUDA_CHECK(hipStreamDestroy(stream));
  }

  // Compare results
  std::cout << "\nComparison between generate_scrambled_sobol64_poisson and "
               "run_on_device results:"
            << std::endl;
  const float tolerance = 1e-3f;

  for (int i = 0; i < n; ++i) {
    float diff = std::abs(static_cast<float>(h_data_host[i]) -
                          static_cast<float>(h_data_device[i]));
    std::cout << "Index " << i
              << ": generate_scrambled_sobol64_poisson=" << std::fixed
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

test_generate_scrambled_sobol64_poisson();

}
// ===== End inlined file: test/test_main.cu =====

