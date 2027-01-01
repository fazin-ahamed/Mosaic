fn main() {
    #[cfg(windows)]
    {
        println!("cargo:rerun-if-changed=assets/mosaic-studio.ico");
        println!("cargo:rerun-if-changed=assets/mosaic-studio.rc");
        embed_resource::compile("assets/mosaic-studio.rc", embed_resource::NONE)
            .manifest_required()
            .expect("Windows resources");
    }
    // Some Fedora installations provide the XKB runtime without the linker alias.
    #[cfg(target_os = "linux")]
    if std::env::var("HOST").unwrap() == std::env::var("TARGET").unwrap() {
        let lib = std::path::Path::new("/usr/lib64/libxkbcommon-x11.so.0");
        if lib.exists() && !lib.with_file_name("libxkbcommon-x11.so").exists() {
            let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
            let link = out.join("libxkbcommon-x11.so");
            if !link.exists() {
                std::os::unix::fs::symlink(lib, link).unwrap();
            }
            println!("cargo:rustc-link-search=native={}", out.display());
        }
    }
}
