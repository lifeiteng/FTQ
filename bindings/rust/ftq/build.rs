// SPDX-License-Identifier: AGPL-3.0-only
// Copyright (C) 2026 Feiteng Li. Additional attribution term: see NOTICE.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=FTQ_LIB_DIR");
    println!("cargo:rerun-if-env-changed=FTQ_TEST_COUNTERS");
    println!("cargo:rustc-check-cfg=cfg(ftq_test_counters)");
    if env::var("FTQ_TEST_COUNTERS").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=ftq_test_counters");
    }
    let dir = env::var("FTQ_LIB_DIR").ok().map(PathBuf::from).or_else(|| {
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
        let repo_root = manifest_dir.parent()?.parent()?.parent()?.to_path_buf();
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
            if p.exists() {
                return Some(p);
            }
        }
        None
    });
    if let Some(d) = dir {
        let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        if target_os == "macos" || target_os == "linux" {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", d.display());
        }
    }
}
