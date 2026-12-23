//! Compiles kernels/gtq.cu with nvcc into a static library and links the CUDA
//! runtime. Env overrides: CUDA_PATH (default /opt/cuda), GTQ_CUDA_ARCH
//! (default sm_89), NVCC_CCBIN (default /usr/bin/g++).
use std::{env, path::PathBuf, process::Command};

fn main() {
    let cuda = env::var("CUDA_PATH").unwrap_or_else(|_| "/opt/cuda".into());
    let arch = env::var("GTQ_CUDA_ARCH").unwrap_or_else(|_| "sm_89".into());
    let ccbin = env::var("NVCC_CCBIN").unwrap_or_else(|_| "/usr/bin/g++".into());
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let obj = out.join("gtq.o");
    let lib = out.join("libgtq_cuda.a");

    for f in ["kernels/gtq.cu", "kernels/gtq_sq.cuh", "kernels/gtq_abi.h"] {
        println!("cargo:rerun-if-changed={f}");
    }
    for v in ["CUDA_PATH", "GTQ_CUDA_ARCH", "NVCC_CCBIN"] {
        println!("cargo:rerun-if-env-changed={v}");
    }

    let st = Command::new(format!("{cuda}/bin/nvcc"))
        .args(["-O2", "-std=c++17", "-lineinfo", &format!("-arch={arch}")])
        .args(["-ccbin", &ccbin, "-Xcompiler", "-fPIC", "-c", "kernels/gtq.cu", "-o"])
        .arg(&obj)
        .status()
        .expect("failed to run nvcc (set CUDA_PATH)");
    assert!(st.success(), "nvcc failed");
    let st = Command::new("ar").arg("crs").arg(&lib).arg(&obj).status().unwrap();
    assert!(st.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=gtq_cuda");
    println!("cargo:rustc-link-search=native={cuda}/lib64");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-lib=dylib=vulkan"); // BAR1 VRAM allocation (M6)
}
