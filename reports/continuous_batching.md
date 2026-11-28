# Iteration-level scheduling

StaticBatcher pads prompts on the left and calls the model's greedy generation method. Finishing one row early can leave its slot unused for the rest of that batch.

ContinuousBatchingEngine accepts tokenized request state keyed by request ID. At each iteration the scheduler selects requests, including newly admitted ones. The engine right-pads their full sequences, masks padding, evaluates one model forward, and reads the logits at each sequence's final real token. It appends one greedy token per selected request, records completion on EOS or budget, and asks the scheduler for its next batch.

This is a synchronous, full-context implementation. It recomputes past representations for active requests. Admission between decode steps works through submit and step. The standalone async queue, prefix trie and paged allocation are outside this execution path. Throughput depends on sequence lengths, padding, model and device. See the [algorithm audit](audit/algorithms.md) for tested configurations.
