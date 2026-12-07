fn main() {
    println!("cargo:rustc-link-search=native=/opt/homebrew/lib");
    println!("cargo:rustc-link-lib=dylib=rubberband");
    println!("cargo:rustc-link-arg=-Wl,-rpath,/opt/homebrew/lib");
    // Link macOS system libsqlite3
    println!("cargo:rustc-link-lib=dylib=sqlite3");
}
