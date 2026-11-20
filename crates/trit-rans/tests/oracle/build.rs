fn main() {
    println!("cargo:rerun-if-changed=oracle.c");
    println!("cargo:rerun-if-changed=rans_byte.h");
    if std::env::var_os("CARGO_FEATURE_COMPILE_ORACLE").is_some() {
        cc::Build::new().file("oracle.c").compile("rans_oracle");
    }
}
