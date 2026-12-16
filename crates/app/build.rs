use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows")
        || env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc")
    {
        return;
    }

    let Ok(manifest_dir) = env::var("CARGO_MANIFEST_DIR").map(PathBuf::from) else {
        return;
    };
    let ico_path = manifest_dir
        .join("..")
        .join("..")
        .join("assets")
        .join("icons")
        .join("app.ico");
    println!("cargo:rerun-if-changed={}", ico_path.display());

    if !ico_path.is_file() {
        println!(
            "cargo:warning=Missing Windows icon at {}; skipping PE icon resource.",
            ico_path.display()
        );
        return;
    }

    let Some(rc_exe) = find_rc_exe() else {
        println!("cargo:warning=Windows SDK rc.exe not found; skipping PE icon resource.");
        return;
    };

    let Ok(out_dir) = env::var("OUT_DIR").map(PathBuf::from) else {
        return;
    };
    let rc_path = out_dir.join("airbornesis_app.rc");
    let res_path = out_dir.join("airbornesis_app.res");

    let ico_escaped = ico_path
        .canonicalize()
        .unwrap_or(ico_path)
        .to_string_lossy()
        .trim_start_matches(r"\\?\")
        .replace('\\', "/");

    let major = env::var("CARGO_PKG_VERSION_MAJOR").unwrap_or_else(|_| "0".into());
    let minor = env::var("CARGO_PKG_VERSION_MINOR").unwrap_or_else(|_| "1".into());
    let patch = env::var("CARGO_PKG_VERSION_PATCH").unwrap_or_else(|_| "0".into());
    let ver_str = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.1.0".into());

    let rc_content = format!(
        "1 ICON \"{ico_escaped}\"\n\
         1 VERSIONINFO\n\
         FILEVERSION {major},{minor},{patch},0\n\
         PRODUCTVERSION {major},{minor},{patch},0\n\
         FILEFLAGSMASK 0x3fL\n\
         FILEFLAGS 0x0L\n\
         FILEOS 0x40004L\n\
         FILETYPE 0x1L\n\
         FILESUBTYPE 0x0L\n\
         BEGIN\n\
             BLOCK \"StringFileInfo\"\n\
             BEGIN\n\
                 BLOCK \"040904b0\"\n\
                 BEGIN\n\
                     VALUE \"FileDescription\", \"Airbornesis - Spatial Hand-Pointer & Gesture Controller\"\n\
                     VALUE \"FileVersion\", \"{ver_str}\"\n\
                     VALUE \"InternalName\", \"Airbornesis\"\n\
                     VALUE \"LegalCopyright\", \"Apache-2.0\"\n\
                     VALUE \"OriginalFilename\", \"Airbornesis.exe\"\n\
                     VALUE \"ProductName\", \"Airbornesis\"\n\
                     VALUE \"ProductVersion\", \"{ver_str}\"\n\
                 END\n\
             END\n\
             BLOCK \"VarFileInfo\"\n\
             BEGIN\n\
                 VALUE \"Translation\", 0x0409, 1200\n\
             END\n\
         END\n"
    );

    if fs::write(&rc_path, rc_content).is_err() {
        println!("cargo:warning=Failed to write resource script.");
        return;
    }

    let status = Command::new(&rc_exe)
        .arg("/nologo")
        .arg("/fo")
        .arg(&res_path)
        .arg(&rc_path)
        .status();

    match status {
        Ok(s) if s.success() => {
            println!("cargo:rustc-link-arg-bins={}", res_path.display());
        }
        Ok(s) => {
            panic!("rc.exe failed with status {s}");
        }
        Err(err) => {
            panic!("failed to invoke {}: {err}", rc_exe.display());
        }
    }

    println!("cargo:rustc-link-arg-bins=/DEPENDENTLOADFLAG:0x800");
}

fn find_rc_exe() -> Option<PathBuf> {
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join("rc.exe");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }

    let arch_dir = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86") => "x86",
        Ok("aarch64") => "arm64",
        _ => "x64",
    };

    for root_env in ["ProgramFiles(x86)", "ProgramFiles"] {
        let Some(base) = env::var_os(root_env).map(PathBuf::from) else {
            continue;
        };
        let bin_dir = base.join("Windows Kits").join("10").join("bin");
        if let Some(found) = newest_sdk_rc(&bin_dir, arch_dir) {
            return Some(found);
        }
    }
    None
}

fn newest_sdk_rc(bin_dir: &Path, arch_dir: &str) -> Option<PathBuf> {
    let entries = fs::read_dir(bin_dir).ok()?;
    let mut versions: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    versions.sort();
    for ver in versions.into_iter().rev() {
        let candidate = ver.join(arch_dir).join("rc.exe");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}
