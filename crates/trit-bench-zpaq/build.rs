fn main() {
    println!("cargo:rerun-if-changed=src/shim.cpp");
    println!("cargo:rerun-if-changed=vendor/libzpaq");
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .include("vendor/libzpaq")
        .file("vendor/libzpaq/libzpaq.cpp")
        .file("src/shim.cpp")
        .define("NDEBUG", None)
        .flag_if_supported("-std=c++11")
        .warnings(false);
    if std::env::var("CARGO_CFG_UNIX").is_ok() {
        build.define("unix", None);
    }
    // libzpaq's JIT emits x86-64 code; other targets use its interpreter.
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("x86_64") {
        build.define("NOJIT", None);
    }
    build.compile("trit_bench_zpaq");
}
