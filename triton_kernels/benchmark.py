"""Run the hardware benchmark suite and propagate missing dependencies or failures."""


def run_all_triton_benchmarks():
    from triton_kernels.vector_add import benchmark_triton_add
    from triton_kernels.matmul import benchmark_triton_matmul
    from triton_kernels.softmax import benchmark_triton_softmax
    from triton_kernels.layernorm import benchmark_triton_layernorm
    from triton_kernels.fused_attention import benchmark_triton_attention

    benchmark_triton_add()
    benchmark_triton_matmul()
    benchmark_triton_softmax()
    benchmark_triton_layernorm()
    benchmark_triton_attention()


if __name__ == "__main__":
    run_all_triton_benchmarks()
