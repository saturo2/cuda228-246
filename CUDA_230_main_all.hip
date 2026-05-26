// Auto-generated single-file CUDA program merged from local headers, sources, and test entry point.
// Source directory: CUDA_230

// ===== Begin inlined file: include\fft_helpers.h =====
#ifndef FFT_HELPERS_H
#define FFT_HELPERS_H

#include <hip/hip_runtime.h>
#include <hipfft/hipfftXt.h>
#include <iostream>
#include <stdexcept>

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

__global__ void scaling_kernel(hipfftComplex *data, size_t size, float scale);

void scaleComplex(hipLibXtDesc *desc, const float scale, const size_t N,
                  const int nGPUs);

#endif // FFT_HELPERS_H
// ===== End inlined file: include\fft_helpers.h =====

// ===== Begin inlined file: include\fft_mgpu.h =====
#ifndef FFT_MGPU_H
#define FFT_MGPU_H

#include <array>
#include <complex>
#include <vector>

void fft_3d_mgpu_r2c_c2r_example(std::array<int, 3> &dims,
                                 std::vector<int> &gpus,
                                 std::vector<std::complex<float>> &h_data_in,
                                 std::vector<std::complex<float>> &h_data_out);

#endif // FFT_MGPU_H
// ===== End inlined file: include\fft_mgpu.h =====

// ===== Begin inlined file: helpers\fft_helpers.cu =====

__global__ void scaling_kernel(hipfftComplex *data, size_t size, float scale) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    data[idx].x *= scale;
    data[idx].y *= scale;
  }
}

void scaleComplex(hipLibXtDesc *desc, const float scale, const size_t N,
                  const int nGPUs) {
  int device;
  int threads{1024};

  int dimGrid = (N / nGPUs + threads - 1) / threads;
  int dimBlock = threads;

  for (int i = 0; i < nGPUs; i++) {
    device = desc->descriptor->GPUs[i];
    CUDA_RT_CALL(hipSetDevice(device));

    scaling_kernel<<<dimGrid, dimBlock>>>(
        (hipfftComplex *)desc->descriptor->data[i],
        desc->descriptor->size[i] / sizeof(hipfftComplex), scale);
    if (N / nGPUs != desc->descriptor->size[i] / sizeof(hipfftComplex)) {
      throw std::runtime_error("ERROR: Wrong data size");
    }
  }

  for (int i = 0; i < nGPUs; i++) {
    device = desc->descriptor->GPUs[i];
    CUDA_RT_CALL(hipSetDevice(device));
    CUDA_RT_CALL(hipDeviceSynchronize());
  }
}
// ===== End inlined file: helpers\fft_helpers.cu =====

// ===== Begin inlined file: solution.cu =====

void fft_3d_mgpu_r2c_c2r_example(std::array<int, 3> &dims,
                                 std::vector<int> &gpus,
                                 std::vector<std::complex<float>> &h_data_in,
                                 std::vector<std::complex<float>> &h_data_out) {
  hipfftHandle plan_r2c{};
  hipfftHandle plan_c2r{};
  CUFFT_CALL(hipfftCreate(&plan_r2c));
  CUFFT_CALL(hipfftCreate(&plan_c2r));

#if CUFFT_VERSION >= 10400
  hipStream_t stream{};
  CUDA_RT_CALL(hipStreamCreate(&stream));
  CUFFT_CALL(hipfftSetStream(plan_r2c, stream));
  CUFFT_CALL(hipfftSetStream(plan_c2r, stream));
#endif

  CUFFT_CALL(hipfftXtSetGPUs(plan_r2c, gpus.size(), gpus.data()));
  CUFFT_CALL(hipfftXtSetGPUs(plan_c2r, gpus.size(), gpus.data()));

  size_t workspace_sizes[gpus.size()];
  CUFFT_CALL(hipfftMakePlan3d(plan_r2c, dims[0], dims[1], dims[2], HIPFFT_R2C,
                             workspace_sizes));
  CUFFT_CALL(hipfftMakePlan3d(plan_c2r, dims[0], dims[1], dims[2], HIPFFT_C2R,
                             workspace_sizes));

  hipLibXtDesc *indesc = nullptr;
  CUFFT_CALL(hipfftXtMalloc(plan_r2c, &indesc, HIPFFT_XT_FORMAT_INPLACE));
  CUFFT_CALL(hipfftXtMemcpy(plan_r2c, reinterpret_cast<void *>(indesc),
                           reinterpret_cast<void *>(h_data_in.data()),
                           HIPFFT_COPY_HOST_TO_DEVICE));

  CUFFT_CALL(hipfftXtExecDescriptor(plan_r2c, indesc, indesc, HIPFFT_FORWARD));

  float scale{2.f};
  scaleComplex(indesc, scale, h_data_out.size(), gpus.size());

  CUFFT_CALL(hipfftXtExecDescriptor(plan_c2r, indesc, indesc, HIPFFT_BACKWARD));

  CUFFT_CALL(hipfftXtMemcpy(
      plan_c2r, reinterpret_cast<void *>(h_data_out.data()),
      reinterpret_cast<void *>(indesc), HIPFFT_COPY_DEVICE_TO_HOST));

  CUFFT_CALL(hipfftXtFree(indesc));
  CUFFT_CALL(hipfftDestroy(plan_r2c));
  CUFFT_CALL(hipfftDestroy(plan_c2r));

#if CUFFT_VERSION >= 10400
  CUDA_RT_CALL(hipStreamDestroy(stream));
#endif
}
// ===== End inlined file: solution.cu =====

// ===== Begin inlined file: test/test_main.cu =====
#include <array>
#include <complex>
#include <cstring>
#include <iostream>
#include <nvtx3/nvToolsExt.h>
#include <random>
#include <vector>

// Single GPU version of cuFFT plan for reference.
void single(std::array<int, 3> &dims,
            std::vector<std::complex<float>> &h_data_in,
            std::vector<std::complex<float>> &h_data_out) {

  // Initiate cufft plans, one for r2c and one for c2r
  hipfftHandle plan_r2c{};
  hipfftHandle plan_c2r{};
  CUFFT_CALL(hipfftCreate(&plan_r2c));
  CUFFT_CALL(hipfftCreate(&plan_c2r));

  // Create the plans
  size_t workspace_size;
  CUFFT_CALL(hipfftMakePlan3d(plan_r2c, dims[0], dims[1], dims[2], HIPFFT_R2C,
                             &workspace_size));
  CUFFT_CALL(hipfftMakePlan3d(plan_c2r, dims[0], dims[1], dims[2], HIPFFT_C2R,
                             &workspace_size));

  void *d_data = nullptr;
  size_t datasize = h_data_in.size() * sizeof(std::complex<float>);

  // Copy input data to GPUs
  CUDA_RT_CALL(hipMalloc(&d_data, datasize));
  CUDA_RT_CALL(
      hipMemcpy(d_data, h_data_in.data(), datasize, hipMemcpyHostToDevice));

  // Execute the plan_r2c
  CUFFT_CALL(hipfftXtExec(plan_r2c, d_data, d_data, HIPFFT_FORWARD));

  // Scale complex results
  float scale{2.f};
  int threads{1024};

  int dimGrid = (h_data_in.size() + threads - 1) / threads;
  int dimBlock = threads;
  scaling_kernel<<<dimGrid, dimBlock>>>(
      reinterpret_cast<hipfftComplex *>(d_data), h_data_in.size(), scale);

  // Execute the plan_c2r
  CUFFT_CALL(hipfftXtExec(plan_c2r, d_data, d_data, HIPFFT_BACKWARD));

  // Copy output data to CPU
  CUDA_RT_CALL(
      hipMemcpy(h_data_out.data(), d_data, datasize, hipMemcpyDeviceToHost));
  CUDA_RT_CALL(hipFree(d_data));

  CUFFT_CALL(hipfftDestroy(plan_r2c));
  CUFFT_CALL(hipfftDestroy(plan_c2r));
}

void run_benchmark() {
  std::array<int, 3> dims = {128, 128, 128};
  std::vector<int> gpus = {0, 0};

  size_t element_count = dims[0] * dims[1] * ((dims[2] / 2) + 1);

  std::vector<std::complex<float>> data_in(element_count);
  std::vector<std::complex<float>> data_out(element_count, {-1.0f, -1.0f});

  std::mt19937 gen(42);
  std::uniform_real_distribution<float> dis(0.0f, 1.0f);
  for (size_t i = 0; i < data_in.size(); ++i) {
    data_in[i] = {dis(gen), dis(gen)};
  }

  const int warmup_iters = 3;
  const int timed_iters = 100;

  for (int i = 0; i < warmup_iters; ++i) {
    fft_3d_mgpu_r2c_c2r_example(dims, gpus, data_in, data_out);
  }

  nvtxRangePushA("bench_region");
  for (int i = 0; i < timed_iters; ++i) {
    fft_3d_mgpu_r2c_c2r_example(dims, gpus, data_in, data_out);
  }
  nvtxRangePop();
}

int main(int argc, char *argv[]) {
  if (argc > 1 && std::strcmp(argv[1], "--perf") == 0) {
    run_benchmark();
    return 0;
  }

  auto test_fft_3d_mgpu_r2c_c2r_example = []() {
    std::array<int, 3> dims = {64, 64, 64};
    std::vector<int> gpus = {0, 0};

    size_t element_count = dims[0] * dims[1] * ((dims[2] / 2) + 1);

    std::vector<std::complex<float>> data_in(element_count);
    std::vector<std::complex<float>> data_out(element_count, {-1.0f, -1.0f});
    std::vector<std::complex<float>> data_out_reference(element_count,
                                                        {-1.0f, -1.0f});

    std::mt19937 gen(3);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    for (size_t i = 0; i < data_in.size(); ++i) {
      float real = dis(gen);
      float imag = dis(gen);
      data_in[i] = {real, imag};
    }

    fft_3d_mgpu_r2c_c2r_example(dims, gpus, data_in, data_out);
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

  test_fft_3d_mgpu_r2c_c2r_example();
}
// ===== End inlined file: test/test_main.cu =====

