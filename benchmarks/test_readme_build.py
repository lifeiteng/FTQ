"""Catch stale FTQ entry points in the README benchmark before GPU allocation."""
import os
from pathlib import Path
import shutil
import subprocess
import unittest


class ReadmeBuild(unittest.TestCase):
    def test_benchmark_headers(self):
        root = Path(__file__).resolve().parents[1]
        llama = Path(os.environ.get("LLAMA_CPP_DIR", root.parent / "llama.cpp"))
        ggml = llama / "ggml/include"
        cxx = os.environ.get("CXX", "c++")
        if not (ggml / "ggml-cuda.h").is_file() or not shutil.which(cxx):
            self.skipTest("requires a C++ compiler and sibling ggml headers")
        for backend in ("CUDA", "METAL"):
            with self.subTest(backend=backend):
                subprocess.run([cxx, "-fsyntax-only", "-std=c++17", "-DFTQ_BENCH_USE_" + backend,
                                "-I" + str(root / "include"), "-I" + str(ggml),
                                str(root / "benchmarks/bench_vs_gguf.cpp")], check=True)


if __name__ == "__main__":
    unittest.main()
