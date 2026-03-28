// ModularMatrixBenchmark.cpp
// Модульнa структура: CPU, GPU, Performance

#define CL_TARGET_OPENCL_VERSION 120
#include <CL/opencl.h>

#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <iomanip>

// =================================================
// Модуль вимірювання продуктивності
// =================================================
class PerformanceModule {
public:
    template<typename Func>
    static double measureTimeMs(Func&& func) {
        auto start = std::chrono::high_resolution_clock::now();
        func();
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(end - start).count();
    }
};

// =================================================
// Модуль для CPU-розрахунків (WinAPI - консольна Windows-програма)
// =================================================
class CPUModule {
public:
    static std::vector<float> multiply(const std::vector<float>& A,
        const std::vector<float>& B,
        int N) {
        std::vector<float> C(N * N, 0.0f);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                float sum = 0.0f;
                for (int k = 0; k < N; ++k) {
                    sum += A[i * N + k] * B[k * N + j];
                }
                C[i * N + j] = sum;
            }
        }
        return C;
    }
};

// =================================================
// Модуль для GPU-розрахунків (OpenCL)
// =================================================
class GPUModule {
private:
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_device_id device = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;

public:
    ~GPUModule() { cleanup(); }

    bool initialize() {
        cl_int err;
        cl_platform_id platform;
        cl_uint numPlatforms;

        err = clGetPlatformIDs(1, &platform, &numPlatforms);
        if (err != CL_SUCCESS || numPlatforms == 0) return false;

        err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr);
        if (err != CL_SUCCESS) {
            err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 1, &device, nullptr);
            if (err != CL_SUCCESS) return false;
        }

        context = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
        if (err != CL_SUCCESS) return false;

        queue = clCreateCommandQueue(context, device, 0, &err);
        if (err != CL_SUCCESS) return false;

        const char* kernelSource = R"(
            __kernel void matmul(__global const float* A,
                                __global const float* B,
                                __global float* C,
                                const int N) {
                int row = get_global_id(0);
                int col = get_global_id(1);
                if (row < N && col < N) {
                    float sum = 0.0f;
                    for (int k = 0; k < N; ++k) {
                        sum += A[row * N + k] * B[k * N + col];
                    }
                    C[row * N + col] = sum;
                }
            }
        )";

        program = clCreateProgramWithSource(context, 1, &kernelSource, nullptr, &err);
        if (err != CL_SUCCESS) return false;

        err = clBuildProgram(program, 1, &device, nullptr, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            char log[16384] = { 0 };
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof(log), log, nullptr);
            return false;
        }

        kernel = clCreateKernel(program, "matmul", &err);
        return (err == CL_SUCCESS);
    }

    std::vector<float> multiply(const std::vector<float>& A,
        const std::vector<float>& B,
        int N) {
        cl_int err;
        size_t size = N * N * sizeof(float);

        cl_mem bufA = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, size, (void*)A.data(), &err);
        cl_mem bufB = clCreateBuffer(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, size, (void*)B.data(), &err);
        cl_mem bufC = clCreateBuffer(context, CL_MEM_WRITE_ONLY, size, nullptr, &err);
        if (err != CL_SUCCESS) return {};

        clSetKernelArg(kernel, 0, sizeof(cl_mem), &bufA);
        clSetKernelArg(kernel, 1, sizeof(cl_mem), &bufB);
        clSetKernelArg(kernel, 2, sizeof(cl_mem), &bufC);
        clSetKernelArg(kernel, 3, sizeof(cl_int), &N);

        size_t globalSize[2] = { (size_t)N, (size_t)N };
        err = clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, globalSize, nullptr, 0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            clReleaseMemObject(bufA);
            clReleaseMemObject(bufB);
            clReleaseMemObject(bufC);
            return {};
        }

        clFinish(queue);

        std::vector<float> C(N * N);
        err = clEnqueueReadBuffer(queue, bufC, CL_TRUE, 0, size, C.data(), 0, nullptr, nullptr);

        clReleaseMemObject(bufA);
        clReleaseMemObject(bufB);
        clReleaseMemObject(bufC);

        return (err == CL_SUCCESS) ? C : std::vector<float>();
    }

private:
    void cleanup() {
        if (kernel) clReleaseKernel(kernel);
        if (program) clReleaseProgram(program);
        if (queue) clReleaseCommandQueue(queue);
        if (context) clReleaseContext(context);
    }
};

// =================================================
// Головний клас додатку (взаємодія між модулями)
// =================================================
class BenchmarkApp {
private:
    int N;
    int iterations;
    std::vector<float> A, B;

public:
    BenchmarkApp(int matrixSize = 512, int iters = 3)
        : N(matrixSize), iterations(iters) {
        // Ініціалізація випадкових даних
        A.resize(N * N);
        B.resize(N * N);
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dis(0.0f, 1.0f);
        for (int i = 0; i < N * N; ++i) {
            A[i] = dis(gen);
            B[i] = dis(gen);
        }
    }

    void run() {
        std::cout << std::fixed << std::setprecision(2);
        std::cout << "Benchmark mnozhennia matryts " << N << "x" << N
            << " (" << iterations << " zapuskiv)\n\n";

        // --- CPU Benchmark ---
        double cpuTime = 0.0;
        std::vector<float> cpuResult;
        for (int i = 0; i < iterations; ++i) {
            cpuTime += PerformanceModule::measureTimeMs([&]() {
                cpuResult = CPUModule::multiply(A, B, N);
                });
        }
        cpuTime /= iterations;
        std::cout << "[CPU] Serednii chas: " << cpuTime << " ms\n";

        // --- GPU Benchmark ---
        GPUModule gpu;
        double gpuTime = 0.0;
        std::vector<float> gpuResult;
        bool gpuOk = false;

        if (gpu.initialize()) {
            for (int i = 0; i < iterations; ++i) {
                gpuTime += PerformanceModule::measureTimeMs([&]() {
                    gpuResult = gpu.multiply(A, B, N);
                    });
            }
            gpuTime /= iterations;
            gpuOk = !gpuResult.empty();
            std::cout << "[GPU] Serednii chas: " << gpuTime << " ms\n";
        }
        else {
            std::cout << "[GPU] Ne vdalosia initsializuvaty OpenCL.\n";
        }

        // --- Порівняння результатів ---
        if (gpuOk && !cpuResult.empty()) {
            bool match = true;
            for (int i = 0; i < std::min(10, N * N); ++i) {
                if (std::abs(cpuResult[i] - gpuResult[i]) > 1e-3f) {
                    match = false;
                    break;
                }
            }
            std::cout << "[Perevirka] Rezultaty "
                << (match ? "zbihaiutsia" : "NE ZBIHAIIUTSIA") << ".\n";
        }

        // --- Підсумок ---
        if (gpuOk) {
            double speedup = cpuTime / gpuTime;
            std::cout << "\n[Pidsumok] GPU shvydshyi za CPU u "
                << speedup << " raziv.\n";
        }
    }
};

// =================================================
// Точка входу (WinAPI console application)
// =================================================
int main() {
    BenchmarkApp app(512, 3);
    app.run();
    return 0;
}
