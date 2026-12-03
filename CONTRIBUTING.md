# Contributing to FTQ

Thank you for your interest in contributing to **FTQ (Flexible Trellis Quantization)**.

## Contributor License Agreement (CLA)

FTQ is dual-licensed under GNU AGPL-3.0-only (with [NOTICE](NOTICE)) and a Commercial License (see [LICENSING.md](LICENSING.md)). To keep dual licensing possible, every contributor must sign the [Contributor License Agreement (CLA.md)](CLA.md) before a pull request can be merged.

## Development Workflow

1. Fork the repository and create a topic branch from `main`.
2. Build and verify locally:
   ```bash
   cmake --preset macos-arm64   # or linux-x64 / linux-x64-cuda / windows-msvc / windows-msvc-cuda
   cmake --build build/<preset> -j 4
   ./build/<preset>/test_ftq
   ```
3. Run Python and Rust binding tests when modifying public headers, serialization, or bindings:
   ```bash
   FTQ_LIB_PATH=$PWD/build/<preset>/libftq.dylib python -m unittest discover -s bindings/python/tests -p 'test_python.py' -v
   FTQ_LIB_DIR=$PWD/build/<preset> cargo test --manifest-path bindings/rust/Cargo.toml --workspace
   ```
4. Every source file must begin with the two-line SPDX header specified in [LICENSING.md](LICENSING.md):
   ```
   SPDX-License-Identifier: AGPL-3.0-only
   Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.
   ```
5. Open a pull request against `main` with a clear summary of changes and test evidence.
