use std::env;

fn main() {
    println!("cargo:rerun-if-changed=native/bf_rdma_bridge.h");
    println!("cargo:rerun-if-changed=native/bf_rdma_bridge.c");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    // Do NOT link `-lrdma` statically: `bf_rdma_bridge.c` loads
    // `/usr/lib/librdma.dylib` lazily via `dlopen` so the binary runs cleanly
    // on macOS even when `rdma_ctl` is disabled.
    cc::Build::new()
        .file("native/bf_rdma_bridge.c")
        .include("native")
        .flag("-std=c11")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Wno-unused-parameter")
        .compile("bf_rdma_bridge");
}
