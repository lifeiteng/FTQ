# FTQ operator measurements on RTX 4090

Run `python3 -B test_archives.py` here to recompute all latency medians and verify
input, weight and output hashes across both runs. The baseline uses
`bdda6c0` and the tuned build uses `c50c116`.

Each run records 416 timed cases on Qwen3-4B blocks 11 and 18 with 3- and
4-bit dual-rotation weights, FP16 inputs and hot or rotating buffers.
The 294 additional cases on block 35 check numerical behavior at dispatch
boundaries. Samples are from single-stream CUDA Graph replay, SM89 Release,
CUDA 12.9. Latencies in microseconds exclude fitting, transfer and capture.
