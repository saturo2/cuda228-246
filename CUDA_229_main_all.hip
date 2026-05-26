// Auto-generated single-file CUDA program merged from local headers, sources, and test entry point.
// Source directory: CUDA_229

// ===== Begin inlined file: include\cufft_helpers.h =====
#ifndef CUFFT_HELPERS_H
#define CUFFT_HELPERS_H

#include <hip/hip_runtime.h>
#include <hipfft/hipfftXt.h>
#include <iostream>

#define CUDA_RT_CALL(call)                                                     \
  {                                                                            \
    hipError_t cudaStatus = call;                                             \
    if (hipSuccess != cudaStatus) {                                           \
      std::cerr << "ERROR: CUDA RT call \"" #call "\" failed with "            \
                << hipGetErrorString(cudaStatus) << " (" << cudaStatus        \
                << ") at " << __FILE__ << ":" << __LINE__ << std::endl;        \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  }

#define CUFFT_CALL(call)                                                       \
  {                                                                            \
    hipfftResult_t cufftStatus = call;                                          \
    if (HIPFFT_SUCCESS != cufftStatus) {                                        \
      std::cerr << "ERROR: cuFFT call \"" #call "\" failed with error code "   \
                << cufftStatus << " at " << __FILE__ << ":" << __LINE__        \
                << std::endl;                                                  \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  }

#endif // CUFFT_HELPERS_H
// ===== End inlined file: include\cufft_helpers.h =====

// ===== Begin inlined file: include\fft_3d_mgpu.h =====
#ifndef FFT_3D_MGPU_H
#define FFT_3D_MGPU_H

#include <array>
#include <complex>
#include <hipfft/hipfftXt.h>
#include <vector>

void fft_3d_mgpu_c2c_example(std::array<int, 3> &dims, std::vector<int> &gpus,
                             std::vector<std::complex<float>> &h_data_in,
                             std::vector<std::complex<float>> &h_data_out,
                             hipfftXtSubFormat_t subformat);

#endif // FFT_3D_MGPU_H
// ===== End inlined file: include\fft_3d_mgpu.h =====

// ===== Begin inlined file: solution.cu =====

void fft_3d_mgpu_c2c_example(std::array<int, 3> &dims, std::vector<int> &gpus,
                             std::vector<std::complex<float>> &h_data_in,
                             std::vector<std::complex<float>> &h_data_out,
                             hipfftXtSubFormat_t subformat) {
  hipfftHandle plan{};
  CUFFT_CALL(hipfftCreate(&plan));

#if CUFFT_VERSION >= 10400
  hipStream_t stream{};
  CUDA_RT_CALL(hipStreamCreate(&stream));
  CUFFT_CALL(hipfftSetStream(plan, stream));
#endif

  CUFFT_CALL(hipfftXtSetGPUs(plan, gpus.size(), gpus.data()));

  size_t workspace_sizes[gpus.size()];
  CUFFT_CALL(hipfftMakePlan3d(plan, dims[0], dims[1], dims[2], HIPFFT_C2C,
                             workspace_sizes));

  hipLibXtDesc *indesc = nullptr;
  CUFFT_CALL(hipfftXtMalloc(plan, &indesc, subformat));
  CUFFT_CALL(hipfftXtMemcpy(plan, reinterpret_cast<void *>(indesc),
                           reinterpret_cast<void *>(h_data_in.data()),
                           HIPFFT_COPY_HOST_TO_DEVICE));
  CUFFT_CALL(hipfftXtExecDescriptor(plan, indesc, indesc, HIPFFT_FORWARD));
  CUFFT_CALL(hipfftXtMemcpy(plan, reinterpret_cast<void *>(h_data_out.data()),
                           reinterpret_cast<void *>(indesc),
                           HIPFFT_COPY_DEVICE_TO_HOST));
  CUFFT_CALL(hipfftXtFree(indesc));
  CUFFT_CALL(hipfftDestroy(plan));

#if CUFFT_VERSION >= 10400
  CUDA_RT_CALL(hipStreamDestroy(stream));
#endif
}
// ===== End inlined file: solution.cu =====

// ===== Begin inlined file: test/test_main.cu =====
#include <array>
#include <cmath>
#include <complex>
#include <cstring>

#include <hipfft/hipfftXt.h>
#include <iostream>
#include <nvtx3/nvToolsExt.h>
#include <random>
#include <vector>

// Single GPU version of cuFFT plan for reference.
void single(std::array<int, 3> &dims,
            std::vector<std::complex<float>> &h_data_in,
            std::vector<std::complex<float>> &h_data_out) {
  hipfftHandle plan{};
  CUFFT_CALL(hipfftCreate(&plan));

  size_t workspace_size;
  CUFFT_CALL(hipfftMakePlan3d(plan, dims[0], dims[1], dims[2], HIPFFT_C2C,
                             &workspace_size));

  void *d_data;
  size_t datasize = h_data_in.size() * sizeof(std::complex<float>);

  CUDA_RT_CALL(hipMalloc(&d_data, datasize));
  CUDA_RT_CALL(
      hipMemcpy(d_data, h_data_in.data(), datasize, hipMemcpyHostToDevice));

  CUFFT_CALL(hipfftXtExec(plan, d_data, d_data, HIPFFT_FORWARD));

  CUDA_RT_CALL(
      hipMemcpy(h_data_out.data(), d_data, datasize, hipMemcpyDeviceToHost));
  CUDA_RT_CALL(hipFree(d_data));

  CUFFT_CALL(hipfftDestroy(plan));
}

void run_benchmark() {
  std::array<int, 3> dims = {128, 128, 128};
  std::vector<int> gpus = {0, 0};

  size_t element_count = dims[0] * dims[1] * dims[2];

  std::vector<std::complex<float>> data_in(element_count);
  std::vector<std::complex<float>> data_out(element_count);

  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dis(0.0f, 1.0f);
  for (size_t i = 0; i < data_in.size(); ++i) {
    data_in[i] = {dis(gen), dis(gen)};
  }

  hipfftXtSubFormat_t decomposition = HIPFFT_XT_FORMAT_INPLACE;

  // Warmup
  for (int i = 0; i < 3; ++i) {
    fft_3d_mgpu_c2c_example(dims, gpus, data_in, data_out, decomposition);
  }
  CUDA_RT_CALL(hipDeviceSynchronize());

  // Timed region
  nvtxRangePushA("bench_region");
  for (int i = 0; i < 100; ++i) {
    fft_3d_mgpu_c2c_example(dims, gpus, data_in, data_out, decomposition);
  }
  CUDA_RT_CALL(hipDeviceSynchronize());
  nvtxRangePop();
}

int main(int argc, char *argv[]) {
if (argc > 1 && std::strcmp(argv[1], "--perf") == 0) {
  run_benchmark();
  return 0;
}

auto test_fft_3d_mgpu_c2c_example = []() {
  std::array<int, 3> dims = {32, 32, 32};
  std::vector<int> gpus = {0, 0};

  size_t element_count = dims[0] * dims[1] * dims[2];

  std::vector<std::complex<float>> data_in(element_count);
  std::vector<std::complex<float>> data_out_reference(element_count,
                                                      {-1.0f, -1.0f});
  std::vector<std::complex<float>> data_out(element_count, {-0.5f, -0.5f});

  std::mt19937 gen(3);
  std::uniform_real_distribution<float> dis(0.0f, 1.0f);
  for (size_t i = 0; i < data_in.size(); ++i) {
    float real = dis(gen);
    float imag = dis(gen);
    data_in[i] = {real, imag};
  }

  hipfftXtSubFormat_t decomposition = HIPFFT_XT_FORMAT_INPLACE;

  fft_3d_mgpu_c2c_example(dims, gpus, data_in, data_out, decomposition);
  single(dims, data_in, data_out_reference);

  // Verify results
  double error = 0.0;
  double ref = 0.0;
  for (size_t i = 0; i < element_count; ++i) {
    error += std::norm(data_out[i] - data_out_reference[i]);
    ref += std::norm(data_out_reference[i]);
  }

  double l2_error =
      (ref == 0.0) ? std::sqrt(error) : std::sqrt(error) / std::sqrt(ref);
  if (l2_error < 0.001) {
    std::cout << "PASSED with L2 error = " << l2_error << std::endl;
  } else {
    std::cerr << "FAILED with L2 error = " << l2_error << std::endl;
    std::exit(EXIT_FAILURE);
  }
};

test_fft_3d_mgpu_c2c_example();

}
// ===== End inlined file: test/test_main.cu =====

