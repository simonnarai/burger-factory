use std::env;

fn main() {
    println!("cargo:rerun-if-changed=native/bf_metal_bridge.h");
    println!("cargo:rerun-if-changed=native/bf_metal_bridge.mm");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "macos" {
        return;
    }

    cc::Build::new()
        .file("native/bf_metal_bridge.mm")
        .cpp(true)
        .flag("-ObjC++")
        .flag("-std=c++17")
        .flag("-fobjc-arc")
        .flag("-Wno-deprecated-declarations")
        .compile("bf_metal_bridge");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
