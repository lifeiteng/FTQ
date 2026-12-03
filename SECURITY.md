# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `1.0.x` | Yes |

## Threat Model

FTQ parses binary `.ftq` blobs and FTQ `.safetensors` files that may originate from untrusted model checkpoints. Memory safety issues (out-of-bounds reads/writes, integer overflows in shape/stride/offset validation, GPU buffer bounds bypasses, or parser crashes) are treated as security vulnerabilities.

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Instead, report vulnerabilities privately by emailing **Feiteng Li** at `lifeiteng0422@gmail.com` with:

- A clear description of the issue and affected API / backend (CPU, CUDA, Metal, Python, Rust).
- A minimal reproducer (input blob, shape/flags, or test script).
- Your platform, compiler/toolkit version, and commit SHA.

We aim to acknowledge reports within 72 hours and coordinate a fix and disclosure timeline with you.
