# Dense key/value cache

A causal transformer's attention layer stores keys and values for past tokens so the next decode step can reuse them. For uniform full-attention layers, the logical payload is

$$M = 2LBH_{kv}TDs.$$

Here (L) counts layers, (B) counts sequences, (H_{kv}) counts key/value heads, (T) counts cached positions, (D) counts features per head, and (s) measures bytes per scalar. The factor of two accounts for keys and values. Sliding-window layers, offloaded caches, quantization metadata, and padding can change physical storage. CUDA allocator high-water marks also include model weights, temporary tensors and outputs.

At fixed architecture and batch size, computing all dense causal attention scores for a prefix costs quadratic work in its length. Querying existing keys with one new token costs linear attention work at that step. Dense cache storage grows linearly with length.

The standalone KVCacheManager reserves one dense K and V tensor per layer with a fixed sequence capacity. Its update method accepts full per-layer states. The model-generation experiment uses Transformers' own past_key_values. Paged allocation would require a block allocator, per-request block tables, and model-side attention that consumes those tables. Those components are absent here.
