"""Wall-clock timing at the decoder boundary for a single generate call."""
import time

import torch
from transformers import StoppingCriteria


class FirstTokenClock(StoppingCriteria):
    """Observe the first completed generation step without stopping decoding."""

    def __init__(self):
        self.timestamp = None

    def __call__(self, input_ids, scores, **kwargs):
        if self.timestamp is None:
            if input_ids.is_cuda:
                torch.cuda.synchronize(input_ids.device)
            self.timestamp = time.perf_counter()
        return False


def timed_generate(model, inputs, **kwargs):
    device = inputs["input_ids"].device
    clock = FirstTokenClock()
    criteria = list(kwargs.pop("stopping_criteria", None) or [])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, stopping_criteria=[*criteria, clock], **kwargs)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    end = time.perf_counter()
    if clock.timestamp is None:
        raise ValueError("Generation produced no observable token step")
    return output, end - start, clock.timestamp - start


def generated_rows(output, input_width, eos_token_id):
    """Count the terminating EOS once and omit padding after it."""
    eos = set(eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id])
    rows = output[:, input_width:].tolist()
    for i, row in enumerate(rows):
        for j, token in enumerate(row):
            if token in eos:
                rows[i] = row[:j + 1]
                break
    return rows
