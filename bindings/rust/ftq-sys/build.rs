// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=FTQ_LIB_DIR");

    let mut search_dirs: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = env::var("FTQ_LIB_DIR") {
        if !dir.is_empty() {
            search_dirs.push(PathBuf::from(dir));
        }
    }
    if let Ok(manifest_dir) = env::var("CARGO_MANIFEST_DIR") {
        let p0 = PathBuf::from(manifest_dir);
        if let Some(repo_root) = p0.parent().and_then(|p| p.parent()).and_then(|p| p.parent()) {
            for rel in &[
                "build/macos-arm64",
                "build/linux-x64",
                "build/linux-x64-cuda",
                "build/windows-msvc",
                "build/windows-msvc-cuda",
                "build/windows-msvc/Release",
                "build/windows-msvc-cuda/Release",
                "build",
            ] {
                let p = repo_root.join(rel);
                if p.exists() && !search_dirs.iter().any(|x| x == &p) {
                    search_dirs.push(p);
                }
            }
        }
    }

    for d in &search_dirs {
        println!("cargo:rustc-link-search=native={}", d.display());
    }
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if let Some(first) = search_dirs.first() {
        println!("cargo:LIB_DIR={}", first.display());
        if target_os == "macos" || target_os == "linux" {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", first.display());
        }
    }

    println!("cargo:rustc-link-lib=dylib=ftq");
}
