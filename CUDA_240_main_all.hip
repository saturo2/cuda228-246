// Auto-generated single-file CUDA program merged from local headers, sources, and test entry point.
// Source directory: CUDA_240

// ===== Begin inlined file: include\cuda_utils.h =====
#ifndef CUDA_UTILS_H
#define CUDA_UTILS_H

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

#endif // CUDA_UTILS_H
// ===== End inlined file: include\cuda_utils.h =====

// ===== Begin inlined file: include\curand_normal.h =====
#ifndef CURAND_NORMAL_H
#define CURAND_NORMAL_H

#include <vector>


void generate_scrambled_sobol32_normal(int n, float mean, float stddev,
                                       unsigned long long offset,
                                       hiprandOrdering_t order,
                                       std::vector<float> &h_data);

#endif // CURAND_NORMAL_H
// ===== End inlined file: include\curand_normal.h =====

// ===== Begin inlined file: solution.cu =====

void generate_scrambled_sobol32_normal(int n, float mean, float stddev,
                                       unsigned long long offset,
                                       hiprandOrdering_t order,
                                       std::vector<float> &h_data) {
  hiprandGenerator_t gen;

  CURAND_CHECK(
      hiprandCreateGeneratorHost(&gen, HIPRAND_RNG_QUASI_SCRAMBLED_SOBOL32));

  CURAND_CHECK(hiprandSetGeneratorOffset(gen, offset));

  CURAND_CHECK(hiprandSetGeneratorOrdering(gen, order));

  CURAND_CHECK(hiprandGenerateNormal(gen, h_data.data(), n, mean, stddev));

  CURAND_CHECK(hiprandDestroyGenerator(gen));
}
// ===== End inlined file: solution.cu =====

// ===== Begin inlined file: test/test_main.cu =====
#include <cmath>
#include <iomanip>
#include <vector>

int main() {
auto test_generate_scrambled_sobol32_normal = []() {
  const int n = 10;
  const float mean = 1.0f;
  const float stddev = 2.0f;
  const unsigned long long offset = 0ULL;
  hiprandOrdering_t order = HIPRAND_ORDERING_QUASI_DEFAULT;

  std::vector<float> h_data_host(n, 0);
  std::vector<float> h_data_device(n, 0);

  generate_scrambled_sobol32_normal(n, mean, stddev, offset, order,
                                    h_data_host);

  // Generate reference results
  {
    hipStream_t stream = NULL;
    hiprandGenerator_t gen = NULL;
    CUDA_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    float *d_data = nullptr;

    CUDA_CHECK(hipMalloc(reinterpret_cast<void **>(&d_data),
                          sizeof(float) * h_data_device.size()));
    CURAND_CHECK(
        hiprandCreateGenerator(&gen, HIPRAND_RNG_QUASI_SCRAMBLED_SOBOL32));
    CURAND_CHECK(hiprandSetStream(gen, stream));
    CURAND_CHECK(hiprandSetGeneratorOffset(gen, offset));
    CURAND_CHECK(hiprandSetGeneratorOrdering(gen, order));
    CURAND_CHECK(
        hiprandGenerateNormal(gen, d_data, h_data_device.size(), mean, stddev));
    CUDA_CHECK(hipMemcpyAsync(h_data_device.data(), d_data,
                               sizeof(float) * h_data_device.size(),
                               hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipStreamSynchronize(stream));
    CUDA_CHECK(hipFree(d_data));
    CURAND_CHECK(hiprandDestroyGenerator(gen));
    CUDA_CHECK(hipStreamDestroy(stream));
  }

  // Compare results
  std::cout << "\nComparison between generate_scrambled_sobol32_normal and "
               "run_on_device results:"
            << std::endl;
  const float tolerance = 1e-3f;

  for (int i = 0; i < n; ++i) {
    float diff = std::abs(h_data_host[i] - h_data_device[i]);
    std::cout << "Index " << i
              << ": generate_scrambled_sobol32_normal=" << std::fixed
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

test_generate_scrambled_sobol32_normal();

}
// ===== End inlined file: test/test_main.cu =====

