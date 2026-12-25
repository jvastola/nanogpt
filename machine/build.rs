// TINY_PROGRAM is optional. Only the compiled program goes into a deployed image.
fn main() {
    println!("cargo:rerun-if-env-changed=TINY_PROGRAM");
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("boot.tsm");
    if let Some(path) = std::env::var_os("TINY_PROGRAM") {
        let path = std::path::PathBuf::from(path);
        assert!(path.is_absolute(), "TINY_PROGRAM must be an absolute path");
        println!("cargo:rerun-if-changed={}", path.display());
        assert!(
            std::fs::metadata(&path).unwrap().len() <= 1 << 20,
            "program exceeds 1 MiB"
        );
        std::fs::copy(path, out).unwrap();
    } else {
        std::fs::write(out, []).unwrap();
    }
}
