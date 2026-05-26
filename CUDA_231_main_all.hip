// Auto-generated single-file CUDA program merged from local headers, sources, and test entry point.
// Source directory: CUDA_231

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

// ===== Begin inlined file: include\generate_lognormal.h =====
#ifndef GENERATE_LOGNORMAL_H
#define GENERATE_LOGNORMAL_H

#include <vector>


void generate_lognormal(int n, float mean, float stddev,
                        unsigned long long offset, unsigned long long seed,
                        hiprandOrdering_t order, std::vector<float> &h_data);

#endif // GENERATE_LOGNORMAL_H
// ===== End inlined file: include\generate_lognormal.h =====

// ===== Begin inlined file: solution.cu =====

void generate_lognormal(int n, float mean, float stddev,
                        unsigned long long offset, unsigned long long seed,
                        hiprandOrdering_t order, std::vector<float> &h_data) {
  hiprandGenerator_t gen;

  CURAND_CHECK(hiprandCreateGeneratorHost(&gen, HIPRAND_RNG_PSEUDO_MRG32K3A));

  CURAND_CHECK(hiprandSetGeneratorOffset(gen, offset));

  CURAND_CHECK(hiprandSetGeneratorOrdering(gen, order));

  CURAND_CHECK(hiprandSetPseudoRandomGeneratorSeed(gen, seed));

  CURAND_CHECK(hiprandGenerateLogNormal(gen, h_data.data(), n, mean, stddev));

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

int main(int argc, char *argv[]) {

bool perf_mode = false;
for (int i = 1; i < argc; ++i) {
  if (std::strcmp(argv[i], "--perf") == 0) perf_mode = true;
}

if (perf_mode) {
  const int n = 10'000'000;
  const float mean = 1.0f;
  const float stddev = 2.0f;
  const unsigned long long offset = 0ULL;
  const unsigned long long seed = 1234ULL;
  hiprandOrdering_t order = HIPRAND_ORDERING_PSEUDO_BEST;
  std::vector<float> h_data(n, 0);

  const int warmup_iters = 3;
  const int timed_iters = 100;

  for (int i = 0; i < warmup_iters; ++i) {
    generate_lognormal(n, mean, stddev, offset, seed, order, h_data);
  }

  nvtxRangePushA("bench_region");
  for (int i = 0; i < timed_iters; ++i) {
    generate_lognormal(n, mean, stddev, offset, seed, order, h_data);
  }
  nvtxRangePop();

  return 0;
}
auto test_generate_lognormal = []() {
  const int n = 10;
  const float mean = 1.0f;
  const float stddev = 2.0f;
  const unsigned long long offset = 0ULL;
  const unsigned long long seed = 1234ULL;
  hiprandOrdering_t order = HIPRAND_ORDERING_PSEUDO_BEST;

  std::vector<float> h_data_host(n, 0);
  std::vector<float> h_data_device(n, 0);

  generate_lognormal(n, mean, stddev, offset, seed, order, h_data_host);

  // Generate reference results
  {
    hipStream_t stream = NULL;
    hiprandGenerator_t gen = NULL;
    hiprandRngType_t rng = HIPRAND_RNG_PSEUDO_MRG32K3A;
    CUDA_CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    float *d_data = nullptr;

    CUDA_CHECK(hipMalloc(reinterpret_cast<void **>(&d_data),
                          sizeof(float) * h_data_device.size()));
    CURAND_CHECK(hiprandCreateGenerator(&gen, HIPRAND_RNG_PSEUDO_MRG32K3A));
    CURAND_CHECK(hiprandSetStream(gen, stream));
    CURAND_CHECK(hiprandSetGeneratorOffset(gen, offset));
    CURAND_CHECK(hiprandSetGeneratorOrdering(gen, order));
    CURAND_CHECK(hiprandSetPseudoRandomGeneratorSeed(gen, seed));
    CURAND_CHECK(hiprandGenerateLogNormal(gen, d_data, h_data_device.size(),
                                         mean, stddev));
    CUDA_CHECK(hipMemcpyAsync(h_data_device.data(), d_data,
                               sizeof(float) * h_data_device.size(),
                               hipMemcpyDeviceToHost, stream));
    CUDA_CHECK(hipStreamSynchronize(stream));
    CUDA_CHECK(hipFree(d_data));
    CURAND_CHECK(hiprandDestroyGenerator(gen));
    CUDA_CHECK(hipStreamDestroy(stream));
  }

  // Compare results
  std::cout
      << "\nComparison between generate_lognormal and run_on_device results:"
      << std::endl;
  const float tolerance = 1e-3f;

  for (int i = 0; i < n; ++i) {
    float diff =
        std::abs(h_data_host[i] - h_data_device[i]) / std::abs(h_data_host[i]);
    std::cout << "Index " << i << ": generate_lognormal=" << std::fixed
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

test_generate_lognormal();

}
// ===== End inlined file: test/test_main.cu =====

