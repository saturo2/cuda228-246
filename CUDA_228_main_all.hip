// Auto-generated single-file CUDA program merged from local headers, sources, and test entry point.
// Source directory: CUDA_228

// ===== Begin inlined file: include\cuda_helpers.h =====
#ifndef CUDA_HELPERS_H
#define CUDA_HELPERS_H

#include <hip/hip_runtime.h>
#include <hipfft/hipfft.h>
#include <iostream>
#include <cstdlib>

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

#endif // CUDA_HELPERS_H
// ===== End inlined file: include\cuda_helpers.h =====

// ===== Begin inlined file: include\fft_3d_c2c.h =====
#ifndef FFT_3D_C2C_H
#define FFT_3D_C2C_H

#include <array>
#include <complex>
#include <vector>

void fft_3d_c2c_example(std::array<int, 3> &dims, int batch_size,
                        std::vector<std::complex<float>> &data);

#endif // FFT_3D_C2C_H
// ===== End inlined file: include\fft_3d_c2c.h =====

// ===== Begin inlined file: solution.cu =====



__global__ void scaling_kernel(hipfftComplex *data, int size, float scale) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < size) {
    data[idx].x *= scale;
    data[idx].y *= scale;
  }
}

void fft_3d_c2c_example(std::array<int, 3> &dims, int batch_size,
                        std::vector<std::complex<float>> &data) {
  hipfftHandle plan;

  const int fft_size = dims[0] * dims[1] * dims[2];
  const int total_size = fft_size * batch_size;

  hipfftComplex *d_data = nullptr;

  CUFFT_CALL(hipfftPlanMany(&plan, 3, dims.data(), nullptr, 1, 0, nullptr, 1, 0,
                           HIPFFT_C2C, batch_size));

  CUDA_RT_CALL(hipMalloc(reinterpret_cast<void **>(&d_data),
                          sizeof(hipfftComplex) * total_size));
  CUDA_RT_CALL(
      hipMemcpy(d_data, reinterpret_cast<const hipfftComplex *>(data.data()),
                 sizeof(hipfftComplex) * total_size, hipMemcpyHostToDevice));

  CUFFT_CALL(hipfftExecC2C(plan, d_data, d_data, HIPFFT_FORWARD));
  scaling_kernel<<<(total_size + 127) / 128, 128>>>(
      d_data, total_size, 1.f / fft_size);
  CUDA_RT_CALL(hipDeviceSynchronize());
  CUFFT_CALL(hipfftExecC2C(plan, d_data, d_data, HIPFFT_BACKWARD));

  CUDA_RT_CALL(hipMemcpy(reinterpret_cast<hipfftComplex *>(data.data()), d_data,
                          sizeof(hipfftComplex) * total_size,
                          hipMemcpyDeviceToHost));
  CUDA_RT_CALL(hipDeviceSynchronize());
  CUDA_RT_CALL(hipFree(d_data));
  CUFFT_CALL(hipfftDestroy(plan));
}
// ===== End inlined file: solution.cu =====

// ===== Begin inlined file: test/test_main.cu =====
#include <array>
#include <complex>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

static void run_benchmark() {
  const int n = 64;
  const int batch_size = 8;
  const int fft_size = n * n * n;
  std::array<int, 3> dims = {n, n, n};
  std::vector<std::complex<float>> data(fft_size * batch_size);
  for (size_t i = 0; i < data.size(); i++) {
    data[i] = std::complex<float>(static_cast<float>(i % 1000) * 0.001f,
                                  -static_cast<float>(i % 1000) * 0.001f);
  }

  const int warmup = 3;
  const int timed = 100;

  for (int i = 0; i < warmup; i++) {
    std::vector<std::complex<float>> tmp(data);
    fft_3d_c2c_example(dims, batch_size, tmp);
  }
  hipDeviceSynchronize();

  for (int i = 0; i < timed; i++) {
    std::vector<std::complex<float>> tmp(data);
    fft_3d_c2c_example(dims, batch_size, tmp);
  }
  hipDeviceSynchronize();
}

int main(int argc, char *argv[]) {
  if (argc > 1 && std::strcmp(argv[1], "--perf") == 0) {
    run_benchmark();
    return 0;
  }
  const int n = 2;
  const int batch_size = 2;
  const int fft_size = n * n * n;
  std::array<int, 3> dims = {n, n, n};

  std::vector<std::complex<float>> data(fft_size * batch_size);

  for (int i = 0; i < data.size(); i++) {
    data[i] = std::complex<float>(i, -i);
  }

  std::cout << "Input array:\n";
  for (auto &i : data) {
    std::cout << i.real() << " + " << i.imag() << "j\n";
  }
  std::cout << "=====\n";

  fft_3d_c2c_example(dims, batch_size, data);

  std::cout
      << "Output array after Forward, Normalization, and Inverse transform:\n";
  for (auto &i : data) {
    std::cout << i.real() << " + " << i.imag() << "j\n";
  }
  std::cout << "=====\n";

  double error = 0.0;
  double ref = 0.0;
  for (size_t i = 0; i < data.size(); ++i) {
    std::complex<float> expected(i, -static_cast<float>(i));
    error += std::norm(data[i] - expected);
    ref += std::norm(expected);
  }
  double l2_error =
      (ref == 0.0) ? std::sqrt(error) : std::sqrt(error) / std::sqrt(ref);
  if (l2_error < 0.001) {
    std::cout << "PASSED with L2 error = " << l2_error << std::endl;
  } else {
    std::cerr << "FAILED with L2 error = " << l2_error << std::endl;
    std::exit(EXIT_FAILURE);
  }
}
// ===== End inlined file: test/test_main.cu =====

