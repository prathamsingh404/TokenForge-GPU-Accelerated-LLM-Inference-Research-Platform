"""Run the hardware benchmark suite and propagate missing dependencies or failures."""


def run_all_kernel_benchmarks():
    from cuda_kernels.runtime import use_nvrtc
    from cuda_kernels.vector_add import benchmark_vector_add
    from cuda_kernels.matmul import benchmark_matmul
    from cuda_kernels.softmax import benchmark_softmax
    from cuda_kernels.layernorm import benchmark_layernorm
    from cuda_kernels.flash_attention import benchmark_flash_attention

    print("CUDA kernel compiler:", "NVRTC via CuPy" if use_nvrtc() else "nvcc via PyTorch C++ extensions")
    benchmark_vector_add()
    benchmark_matmul()
    benchmark_softmax()
    benchmark_layernorm()
    benchmark_flash_attention()


if __name__ == "__main__":
    run_all_kernel_benchmarks()
