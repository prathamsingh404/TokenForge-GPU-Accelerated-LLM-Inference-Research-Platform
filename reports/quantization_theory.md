# Weight quantization

The FP16 runner loads floating-point weights. FP16 uses fewer exponent bits than FP32. BF16 retains the FP32 exponent width with fewer fraction bits.

A common symmetric demonstration maps a real-valued group X to signed integers using scale S = max(abs(X))/127, round(X/S), and clipping to [−127,127]. An all-zero group needs an explicit zero case. This example illustrates scalar quantization. The INT8 runner delegates the actual mixed-precision decomposition and outlier treatment to bitsandbytes.

The NF4 runner delegates blockwise weight quantization to bitsandbytes. The stored indices refer to a 16-value codebook with per-block scales. The runner requests FP16 computation and double quantization of scales. Embeddings, unconverted layers, metadata and temporary tensors contribute to total memory, so a fourfold end-to-end saving does not follow from the bit widths alone.

The quality helper aggregates shifted-token negative log likelihood across separately tokenized texts. Its bundled sentences are illustrative. Controlled quality claims require a versioned held-out corpus and matched configurations. See the [algorithm audit](audit/algorithms.md) for the observed configurations and limitations.
