# Speculative decoding

For one prompt and a shared token vocabulary, the draft model proposes up to K tokens autoregressively. A target-model forward on the prompt followed by those candidates evaluates all candidate positions and a possible extra token.

With positive temperature, write p and q for the target and draft categorical distributions given the same accepted prefix. Draw the proposal x from q. Accept it with probability min(1, p(x)/q(x)). Upon rejection draw a correction from the normalized positive part of p−q and end the verification block. If all proposals are accepted, draw a bonus token from the target's final distribution. This preserves the target distribution in exact arithmetic. Separate random draws generally produce different texts. With zero temperature, verify the target's greedy choice token by token, ending a block at the first mismatch. Both modes stop at EOS or the request budget.

The draft and target recompute their full input contexts in this implementation. The time cost includes a series of draft forwards and a target forward in every block. A high acceptance rate alone cannot establish a speedup. See the [algorithm audit](audit/algorithms.md) for regression and GPU controls.
