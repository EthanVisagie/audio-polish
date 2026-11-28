use crate::types::{FillerModelStatus, ModelStatus, Preset};
use futures_util::StreamExt;
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

struct Descriptor {
    display_name: &'static str,
    subdir: &'static str,
    filename: &'static str,
    size_mb: u32,
    url: &'static str,
}
fn descriptor(p: Preset) -> Descriptor {
    match p {
    Preset::Isolate => Descriptor { display_name:"Isolate Voice", subdir:"voice-isolator-GGUF", filename:"voice-isolator-offline-f32.gguf", size_mb:244, url:"https://huggingface.co/Etherll/voice-isolator-GGUF/resolve/488f02f87199e3f24ad195b5b2d4b44705aca545/voice-isolator-offline-f32.gguf" },
    Preset::Enhance => Descriptor { display_name:"Clean & Enhance", subdir:"RE-USE-GGUF", filename:"reuse-nemotronlabs-f32.gguf", size_mb:38, url:"https://huggingface.co/audio-cpp/RE-USE-GGUF/resolve/main/reuse-nemotronlabs-f32.gguf" },
    Preset::Rescue => Descriptor { display_name:"Full Rescue", subdir:"Sidon-GGUF", filename:"sidon-v0.1-f32.gguf", size_mb:939, url:"https://huggingface.co/audio-cpp/audio.cpp-gguf/resolve/main/Sidon-GGUF/sidon-v0.1-f32.gguf" },
}
}
fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()?
        .parent()
        .map(Path::to_path_buf)
}

pub fn find_model_path(preset: Preset, models_dir: &Path) -> Option<PathBuf> {
    let d = descriptor(preset);
    let mut candidates = vec![
        models_dir.join(d.subdir).join(d.filename),
        models_dir.join(d.filename),
    ];
    if let Some(e) = exe_dir() {
        candidates.push(e.join("resources/models").join(d.subdir).join(d.filename));
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.join("spike/models").join(d.subdir).join(d.filename));
        if let Some(p) = cwd.parent() {
            candidates.push(p.join("spike/models").join(d.subdir).join(d.filename));
        }
    }
    candidates.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("spike/models")
            .join(d.subdir)
            .join(d.filename),
    );
    candidates
        .into_iter()
        .find(|p| {
            p.is_file()
                && std::fs::metadata(p)
                    .map(|m| m.len() > 1_048_576)
                    .unwrap_or(false)
        })
        .map(|p| crate::media::normalize_os_path(&p))
}
pub fn list_model_statuses(models_dir: &Path) -> Vec<ModelStatus> {
    [Preset::Isolate, Preset::Enhance, Preset::Rescue]
        .into_iter()
        .map(|p| {
            let d = descriptor(p);
            let path = find_model_path(p, models_dir);
            ModelStatus {
                preset: p,
                display_name: d.display_name.into(),
                installed: path.is_some(),
                size_mb: d.size_mb,
                path: path.map(|x| x.to_string_lossy().into_owned()),
                downloading: false,
                progress: 0.0,
            }
        })
        .collect()
}
fn search_bin(names: &[&str], extra: &[PathBuf]) -> Option<PathBuf> {
    let mut paths = extra.to_vec();
    if let Ok(path) = std::env::var("PATH") {
        paths.extend(
            std::env::split_paths(&path).flat_map(|p| names.iter().map(move |n| p.join(n))),
        );
    }
    paths.into_iter().find(|p| p.is_file())
}
pub fn find_audiocpp_cli() -> Option<PathBuf> {
    let mut e = Vec::new();
    if let Some(x) = exe_dir() {
        e.push(x.join("resources/bin/audiocpp_cli"));
        e.push(x.join("resources/bin/audiocpp_cli.exe"));
    }
    if let Ok(c) = std::env::current_dir() {
        e.push(c.join("spike/bin/audiocpp/audiocpp_cli"));
        e.push(c.join("spike/bin/audiocpp/audiocpp_cli.exe"));
        if let Some(p) = c.parent() {
            e.push(p.join("spike/bin/audiocpp/audiocpp_cli"));
            e.push(p.join("spike/bin/audiocpp/audiocpp_cli.exe"));
        }
    }
    let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
    e.push(dev.join("spike/bin/audiocpp/audiocpp_cli"));
    e.push(dev.join("spike/bin/audiocpp/audiocpp_cli.exe"));
    search_bin(&["audiocpp_cli", "audiocpp_cli.exe"], &e)
        .map(|p| crate::media::normalize_os_path(&p))
}

pub const CUDA_BIN_URL: &str =
    "https://github.com/0xShug0/audio.cpp/releases/download/v0.9.6/audio-v0.9.6-bin-windows-x64-cuda12.4.zip";
pub const CUDA_CUDART_URL: &str =
    "https://github.com/0xShug0/audio.cpp/releases/download/v0.9.6/audio-v0.9.6-cudart-windows-x64-cuda12.4.zip";
pub const CUDA_BIN_EST_BYTES: u64 = 471_249_296;
pub const CUDA_CUDART_EST_BYTES: u64 = 607_273_675;

pub fn cuda_install_dir() -> Option<PathBuf> {
    dirs::data_local_dir().map(|d| d.join("AudioPolish").join("bin").join("cuda"))
}

/// Returns `true` only when `cuda_cli` lives inside the user-managed `install_dir`
/// (e.g., `%LOCALAPPDATA%/AudioPolish/bin/cuda/`), rather than a bundled or dev folder.
pub fn is_cuda_path_removable(cuda_cli: Option<&Path>, install_dir: Option<&Path>) -> bool {
    let (Some(cli), Some(dir)) = (cuda_cli, install_dir) else {
        return false;
    };
    let norm_cli = crate::media::normalize_os_path(cli);
    let norm_dir = crate::media::normalize_os_path(dir);
    let cli_key = crate::media::path_dedupe_key(&norm_cli.to_string_lossy());
    let mut dir_key = crate::media::path_dedupe_key(&norm_dir.to_string_lossy());
    let sep = if cfg!(windows) { '\\' } else { '/' };
    while dir_key.len() > 1 && dir_key.ends_with(sep) {
        dir_key.pop();
    }
    if dir_key.is_empty() {
        return false;
    }
    cli_key == dir_key
        || cli_key
            .strip_prefix(&dir_key)
            .map_or(false, |rest| rest.starts_with(sep))
}

/// Locate the optional Windows NVIDIA CUDA `audiocpp_cli.exe` binary.
/// Searches the user install directory first, then the repository dev path.
pub fn find_cuda_audiocpp_cli() -> Option<PathBuf> {
    #[cfg(not(windows))]
    {
        None
    }
    #[cfg(windows)]
    {
        let mut candidates = Vec::new();
        if let Some(dir) = cuda_install_dir() {
            candidates.push(dir.join("audiocpp_cli.exe"));
        }
        if let Ok(c) = std::env::current_dir() {
            candidates.push(c.join("spike/bench/audiocpp_cuda/audiocpp_cli.exe"));
            if let Some(p) = c.parent() {
                candidates.push(p.join("spike/bench/audiocpp_cuda/audiocpp_cli.exe"));
            }
        }
        let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        candidates.push(dev.join("spike/bench/audiocpp_cuda/audiocpp_cli.exe"));
        candidates
            .into_iter()
            .find(|p| p.is_file())
            .map(|p| crate::media::normalize_os_path(&p))
    }
}

/// Validate a zip archive entry name to prevent zip-slip directory traversal
/// (`..`, leading slashes, Windows drive prefixes, or empty segments).
pub fn validate_zip_entry_path(raw: &str) -> Result<PathBuf, String> {
    let normalized = raw.replace('\\', "/");
    if normalized.is_empty() || normalized.starts_with('/') {
        return Err(format!("Unsafe absolute zip entry path: {raw}"));
    }
    let bytes = normalized.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(format!("Unsafe drive-prefixed zip entry path: {raw}"));
    }
    let mut clean = PathBuf::new();
    for component in Path::new(&normalized).components() {
        match component {
            std::path::Component::Normal(part) => clean.push(part),
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir
            | std::path::Component::RootDir
            | std::path::Component::Prefix(_) => {
                return Err(format!("Unsafe zip entry path traversal: {raw}"));
            }
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(format!("Empty zip entry path: {raw}"));
    }
    Ok(clean)
}

#[cfg(windows)]
fn extract_zip_safe(zip_path: &Path, dest_root: &Path, cancel: &AtomicBool) -> Result<(), String> {
    use std::io::{Read, Write};

    let file = std::fs::File::open(zip_path).map_err(|e| format!("Failed to open zip: {e}"))?;
    let mut archive =
        zip::ZipArchive::new(file).map_err(|e| format!("Invalid zip archive: {e}"))?;
    std::fs::create_dir_all(dest_root).map_err(|e| e.to_string())?;
    let canonical_root = std::fs::canonicalize(dest_root).unwrap_or_else(|_| dest_root.to_path_buf());
    let mut copy_buf = vec![0u8; 65_536];

    for i in 0..archive.len() {
        if cancel.load(Ordering::Relaxed) {
            return Err("Download cancelled".into());
        }
        let mut entry = archive.by_index(i).map_err(|e| e.to_string())?;
        let raw_name = entry.name().to_string();
        if raw_name.trim().is_empty() {
            continue;
        }
        let rel = validate_zip_entry_path(&raw_name)?;
        let out_path = dest_root.join(&rel);
        if !out_path.starts_with(dest_root) {
            return Err(format!("Zip entry escapes destination directory: {raw_name}"));
        }
        if entry.is_dir() {
            std::fs::create_dir_all(&out_path).map_err(|e| e.to_string())?;
        } else {
            if let Some(parent) = out_path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                if let Ok(canon_parent) = std::fs::canonicalize(parent) {
                    if !canon_parent.starts_with(&canonical_root) {
                        return Err(format!(
                            "Zip entry resolves outside destination directory: {raw_name}"
                        ));
                    }
                }
            }
            let mut out_file =
                std::fs::File::create(&out_path).map_err(|e| format!("Create {}: {e}", rel.display()))?;
            loop {
                if cancel.load(Ordering::Relaxed) {
                    return Err("Download cancelled".into());
                }
                let n = entry
                    .read(&mut copy_buf)
                    .map_err(|e| format!("Extract {}: {e}", rel.display()))?;
                if n == 0 {
                    break;
                }
                out_file
                    .write_all(&copy_buf[..n])
                    .map_err(|e| format!("Extract {}: {e}", rel.display()))?;
            }
        }
    }
    Ok(())
}

#[cfg(windows)]
struct StagingDirGuard(PathBuf);
#[cfg(windows)]
impl Drop for StagingDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(windows)]
async fn download_url_to_file<F>(
    client: &reqwest::Client,
    url: &str,
    dest: &Path,
    cancel: &AtomicBool,
    on_chunk: &mut F,
) -> Result<u64, String>
where
    F: FnMut(u64, Option<u64>),
{
    use tokio::io::AsyncWriteExt;

    let resp = client
        .get(url)
        .header(reqwest::header::USER_AGENT, "AudioPolish/0.1")
        .send()
        .await
        .map_err(|e| format!("Download failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("Download failed with HTTP {}", resp.status()));
    }
    let content_len = resp.content_length();
    let mut file = tokio::fs::File::create(dest)
        .await
        .map_err(|e| e.to_string())?;
    let mut written = 0u64;
    let mut stream = resp.bytes_stream();
    while let Some(item) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            return Err("Download cancelled".into());
        }
        let bytes = item.map_err(|e| format!("Download interrupted: {e}"))?;
        file.write_all(&bytes).await.map_err(|e| e.to_string())?;
        written += bytes.len() as u64;
        on_chunk(written, content_len);
    }
    file.flush().await.map_err(|e| e.to_string())?;
    Ok(written)
}

#[cfg(windows)]
fn replace_dir_atomic(src_dir: &Path, dst_dir: &Path) -> Result<(), String> {
    if dst_dir.exists() {
        let backup = dst_dir.with_file_name(format!("cuda.bak.{}", uuid::Uuid::new_v4()));
        std::fs::rename(dst_dir, &backup)
            .map_err(|e| format!("Could not replace existing CUDA directory: {e}"))?;
        match std::fs::rename(src_dir, dst_dir) {
            Ok(()) => {
                let _ = std::fs::remove_dir_all(&backup);
                Ok(())
            }
            Err(e) => {
                let _ = std::fs::rename(&backup, dst_dir);
                Err(format!("Failed to finalize CUDA directory: {e}"))
            }
        }
    } else {
        std::fs::rename(src_dir, dst_dir)
            .map_err(|e| format!("Failed to move CUDA directory into place: {e}"))
    }
}

/// Download, safely extract, verify via `--list-devices --json`, and atomically install
/// the optional Windows NVIDIA CUDA 12.4 accelerator into `%LOCALAPPDATA%/AudioPolish/bin/cuda/`.
pub async fn install_cuda_accelerator<F>(
    cancel: Arc<AtomicBool>,
    on_progress: F,
) -> Result<PathBuf, String>
where
    F: Fn(&str, u64, u64, f32) + Send + Sync,
{
    #[cfg(not(windows))]
    {
        let _ = (cancel, on_progress);
        return Err("NVIDIA CUDA accelerator is only available on Windows".into());
    }

    #[cfg(windows)]
    {
        let target_dir =
            cuda_install_dir().ok_or("Could not resolve local application data directory")?;
        let bin_parent = target_dir
            .parent()
            .ok_or("Invalid CUDA install directory")?
            .to_path_buf();
        tokio::fs::create_dir_all(&bin_parent)
            .await
            .map_err(|e| e.to_string())?;

        let staging_guard = StagingDirGuard(
            bin_parent.join(format!("cuda.staging.{}", uuid::Uuid::new_v4())),
        );
        let staging_dir = staging_guard.0.clone();
        let extracted_dir = staging_dir.join("extracted");
        tokio::fs::create_dir_all(&extracted_dir)
            .await
            .map_err(|e| e.to_string())?;

        let bin_zip = staging_dir.join("bin.zip");
        let cudart_zip = staging_dir.join("cudart.zip");
        let client = reqwest::Client::new();

        let mut bin_total = CUDA_BIN_EST_BYTES;
        let mut cudart_total = CUDA_CUDART_EST_BYTES;

        on_progress("downloading", 0, bin_total + cudart_total, 0.0);

        let bin_written = download_url_to_file(
            &client,
            CUDA_BIN_URL,
            &bin_zip,
            &cancel,
            &mut |done, len| {
                if let Some(l) = len {
                    bin_total = l;
                }
                let total = (bin_total + cudart_total).max(1);
                let frac = (done as f32 / total as f32).clamp(0.0, 1.0) * 0.85;
                on_progress("downloading", done, total, frac);
            },
        )
        .await?;

        let cudart_written = download_url_to_file(
            &client,
            CUDA_CUDART_URL,
            &cudart_zip,
            &cancel,
            &mut |done, len| {
                if let Some(l) = len {
                    cudart_total = l;
                }
                let total = (bin_written + cudart_total).max(1);
                let cum = bin_written + done;
                let frac = (cum as f32 / total as f32).clamp(0.0, 1.0) * 0.85;
                on_progress("downloading", cum, total, frac);
            },
        )
        .await?;

        let total_dl = bin_written + cudart_written;
        if cancel.load(Ordering::Relaxed) {
            return Err("Download cancelled".into());
        }
        on_progress("extracting", total_dl, total_dl, 0.86);

        let bin_zip_c = bin_zip.clone();
        let cudart_zip_c = cudart_zip.clone();
        let extracted_c = extracted_dir.clone();
        let cancel_extract = Arc::clone(&cancel);
        tokio::task::spawn_blocking(move || -> Result<(), String> {
            extract_zip_safe(&bin_zip_c, &extracted_c, &cancel_extract)?;
            let _ = std::fs::remove_file(&bin_zip_c);
            extract_zip_safe(&cudart_zip_c, &extracted_c, &cancel_extract)?;
            let _ = std::fs::remove_file(&cudart_zip_c);
            Ok(())
        })
        .await
        .map_err(|e| e.to_string())??;

        if cancel.load(Ordering::Relaxed) {
            return Err("Download cancelled".into());
        }
        on_progress("verifying", total_dl, total_dl, 0.95);

        let staged_cli = extracted_dir.join("audiocpp_cli.exe");
        if !staged_cli.is_file() {
            return Err("Downloaded CUDA package did not contain audiocpp_cli.exe".into());
        }

        let probe_cli = staged_cli.clone();
        let probe_ok = tokio::task::spawn_blocking(move || crate::engine::probe_cuda_binary(&probe_cli))
            .await
            .map_err(|e| e.to_string())?;
        if cancel.load(Ordering::Relaxed) {
            return Err("Download cancelled".into());
        }
        if probe_ok.is_none() {
            return Err(
                "CUDA GPU verification failed. Your NVIDIA driver may need updating (driver 551.61+ required for CUDA 12.4). Audio Polish will continue using Vulkan."
                    .into(),
            );
        }

        let target_c = target_dir.clone();
        let extracted_swap = extracted_dir.clone();
        tokio::task::spawn_blocking(move || replace_dir_atomic(&extracted_swap, &target_c))
            .await
            .map_err(|e| e.to_string())??;

        // StagingDirGuard cleans up the now-empty staging wrapper on drop
        drop(staging_guard);
        on_progress("done", total_dl, total_dl, 1.0);
        Ok(crate::media::normalize_os_path(&target_dir))
    }
}

/// Remove the user-installed Windows CUDA accelerator directory to reclaim disk space.
pub fn remove_cuda_accelerator() -> Result<(), String> {
    let dir = cuda_install_dir().ok_or("Could not resolve local application data directory")?;
    if dir.exists() {
        std::fs::remove_dir_all(&dir)
            .map_err(|e| format!("Could not remove CUDA accelerator: {e}"))?;
        Ok(())
    } else if find_cuda_audiocpp_cli().is_some() {
        Err("CUDA binary is loaded from the local dev folder (spike/bench/audiocpp_cuda)".into())
    } else {
        Ok(())
    }
}
pub fn find_ffmpeg() -> Option<PathBuf> {
    let e = exe_dir()
        .map(|x| {
            vec![
                x.join("resources/bin/ffmpeg"),
                x.join("resources/bin/ffmpeg.exe"),
            ]
        })
        .unwrap_or_default();
    search_bin(&["ffmpeg", "ffmpeg.exe"], &e)
}
pub fn find_ffprobe() -> Option<PathBuf> {
    let e = exe_dir()
        .map(|x| {
            vec![
                x.join("resources/bin/ffprobe"),
                x.join("resources/bin/ffprobe.exe"),
            ]
        })
        .unwrap_or_default();
    search_bin(&["ffprobe", "ffprobe.exe"], &e)
}
pub fn find_sample_clip() -> Option<PathBuf> {
    let mut c = Vec::new();
    if let Some(x) = exe_dir() {
        c.push(x.join("resources/sample.wav"));
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    c.push(manifest_dir.join("resources/sample.wav"));
    if let Ok(x) = std::env::current_dir() {
        c.push(x.join("src-tauri/resources/sample.wav"));
        c.push(x.join("resources/sample.wav"));
        c.push(x.join("spike/corpus/neville_60s_48k.wav"));
        c.push(x.join("spike/corpus/neville_10s_48k.wav"));
        if let Some(p) = x.parent() {
            c.push(p.join("src-tauri/resources/sample.wav"));
            c.push(p.join("spike/corpus/neville_60s_48k.wav"));
            c.push(p.join("spike/corpus/neville_10s_48k.wav"));
        }
    }
    let dev = manifest_dir.join("..");
    c.push(dev.join("spike/corpus/neville_60s_48k.wav"));
    c.push(dev.join("spike/corpus/neville_10s_48k.wav"));
    c.into_iter()
        .find(|p| p.is_file())
        .map(|p| crate::media::normalize_os_path(&p))
}

pub async fn download_model<F>(
    preset: Preset,
    models_dir: &Path,
    cancel: Arc<AtomicBool>,
    on_progress: F,
) -> Result<PathBuf, String>
where
    F: Fn(u64, u64) + Send + Sync,
{
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let d = descriptor(preset);
    let dest = models_dir.join(d.subdir).join(d.filename);
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| e.to_string())?;
    }
    let part = dest.with_extension(format!(
        "{}.part",
        dest.extension().and_then(|x| x.to_str()).unwrap_or("gguf")
    ));
    let existing = tokio::fs::metadata(&part)
        .await
        .map(|m| m.len())
        .unwrap_or(0);
    let client = reqwest::Client::new();
    let mut req = client.get(d.url);
    if existing > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={existing}-"));
    }
    let resp = req.send().await.map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("Model download failed with HTTP {}", resp.status()));
    }
    let append = existing > 0 && resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    let total = resp.content_length().unwrap_or(0) + if append { existing } else { 0 };
    let mut hasher = Sha256::new();
    if append {
        let mut old = tokio::fs::File::open(&part)
            .await
            .map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; 65_536];
        let mut remaining = existing;
        while remaining > 0 {
            let to_read = (remaining as usize).min(buf.len());
            let n = old
                .read(&mut buf[..to_read])
                .await
                .map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            remaining -= n as u64;
        }
    }
    let mut file = if append {
        tokio::fs::OpenOptions::new()
            .append(true)
            .open(&part)
            .await
            .map_err(|e| e.to_string())?
    } else {
        tokio::fs::File::create(&part)
            .await
            .map_err(|e| e.to_string())?
    };
    let mut downloaded = if append { existing } else { 0 };
    let mut stream = resp.bytes_stream();
    while let Some(item) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            return Err("Download cancelled".into());
        }
        let bytes = item.map_err(|e| e.to_string())?;
        file.write_all(&bytes).await.map_err(|e| e.to_string())?;
        hasher.update(&bytes);
        downloaded += bytes.len() as u64;
        on_progress(downloaded, total);
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    let _digest = hex::encode(hasher.finalize());
    crate::media::replace_file_atomic(&part, &dest)?;
    Ok(dest)
}

pub const FILLER_MODEL_DISPLAY_NAME: &str = "Filler Detector";
pub const FILLER_MODEL_SUBDIR: &str = "filler-detector";
pub const FILLER_MODEL_FILENAME: &str = "filler_detector_int8.onnx";
pub const FILLER_MODEL_SIZE_MB: u32 = 51;
pub const FILLER_MODEL_URL: &str =
    "https://github.com/EthanVisagie/audio-polish/releases/download/v0.1.0/filler_detector_int8.onnx";
pub const FILLER_MODEL_SHA256: &str =
    "4c0f0c45c13fa14026a10a9eee2748f7eb7e86cd475b8764ad28cb870577b13c";

fn filler_model_url() -> (String, bool) {
    match std::env::var("AUDIOPOLISH_FILLER_MODEL_URL")
        .ok()
        .filter(|s| !s.trim().is_empty())
    {
        Some(custom) => (custom, false),
        None => (FILLER_MODEL_URL.to_string(), true),
    }
}

pub fn find_onnxruntime_dylib() -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() {
                return Some(crate::media::normalize_os_path(&p));
            }
        }
    }

    let names: &[&str] = if cfg!(windows) {
        &["onnxruntime.dll"]
    } else if cfg!(target_os = "macos") {
        &["libonnxruntime.dylib"]
    } else {
        &["libonnxruntime.so"]
    };

    let mut extra = Vec::new();
    if let Some(x) = exe_dir() {
        for n in names {
            extra.push(x.join("resources/bin").join(n));
            extra.push(x.join(n));
        }
    }
    if let Ok(c) = std::env::current_dir() {
        for n in names {
            extra.push(c.join("src-tauri/resources/bin").join(n));
            extra.push(c.join("resources/bin").join(n));
            if let Some(p) = c.parent() {
                extra.push(p.join("src-tauri/resources/bin").join(n));
                extra.push(p.join("resources/bin").join(n));
            }
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for n in names {
        extra.push(manifest_dir.join("resources/bin").join(n));
    }

    search_bin(names, &extra).map(|p| crate::media::normalize_os_path(&p))
}

pub fn find_filler_model_path(models_dir: &Path) -> Option<PathBuf> {
    let mut candidates = vec![
        models_dir.join(FILLER_MODEL_SUBDIR).join(FILLER_MODEL_FILENAME),
        models_dir.join(FILLER_MODEL_FILENAME),
    ];
    if let Some(e) = exe_dir() {
        candidates.push(
            e.join("resources/models")
                .join(FILLER_MODEL_SUBDIR)
                .join(FILLER_MODEL_FILENAME),
        );
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(
            cwd.join("training/filler-detector/out")
                .join(FILLER_MODEL_FILENAME),
        );
        if let Some(p) = cwd.parent() {
            candidates.push(
                p.join("training/filler-detector/out")
                    .join(FILLER_MODEL_FILENAME),
            );
        }
    }
    candidates.push(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("training/filler-detector/out")
            .join(FILLER_MODEL_FILENAME),
    );
    candidates
        .into_iter()
        .find(|p| {
            p.is_file()
                && std::fs::metadata(p)
                    .map(|m| m.len() > 1_048_576)
                    .unwrap_or(false)
        })
        .map(|p| crate::media::normalize_os_path(&p))
}

pub fn get_filler_model_status(models_dir: &Path) -> FillerModelStatus {
    let path = find_filler_model_path(models_dir);
    FillerModelStatus {
        display_name: FILLER_MODEL_DISPLAY_NAME.into(),
        installed: path.is_some(),
        size_mb: FILLER_MODEL_SIZE_MB,
        path: path.map(|x| x.to_string_lossy().into_owned()),
        downloading: false,
        progress: 0.0,
    }
}

pub async fn download_filler_model<F>(
    models_dir: &Path,
    cancel: Arc<AtomicBool>,
    on_progress: F,
) -> Result<PathBuf, String>
where
    F: Fn(u64, u64) + Send + Sync,
{
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let dest = models_dir
        .join(FILLER_MODEL_SUBDIR)
        .join(FILLER_MODEL_FILENAME);
    if let Some(parent) = dest.parent() {
        tokio::fs::create_dir_all(parent)
            .await
            .map_err(|e| e.to_string())?;
    }
    let part = dest.with_extension("onnx.part");
    let existing = tokio::fs::metadata(&part)
        .await
        .map(|m| m.len())
        .unwrap_or(0);
    let client = reqwest::Client::new();
    let (url, verify_sha) = filler_model_url();
    let mut req = client
        .get(&url)
        .header(reqwest::header::USER_AGENT, "AudioPolish/0.1");
    if existing > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={existing}-"));
    }
    let resp = req.send().await.map_err(|e| e.to_string())?;
    if !resp.status().is_success() {
        return Err(format!("Filler model download failed with HTTP {}", resp.status()));
    }
    let append = existing > 0 && resp.status() == reqwest::StatusCode::PARTIAL_CONTENT;
    let total = resp.content_length().unwrap_or(0) + if append { existing } else { 0 };
    let mut hasher = Sha256::new();
    if append {
        let mut old = tokio::fs::File::open(&part)
            .await
            .map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; 65_536];
        let mut remaining = existing;
        while remaining > 0 {
            let to_read = (remaining as usize).min(buf.len());
            let n = old
                .read(&mut buf[..to_read])
                .await
                .map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
            remaining -= n as u64;
        }
    }
    let mut file = if append {
        tokio::fs::OpenOptions::new()
            .append(true)
            .open(&part)
            .await
            .map_err(|e| e.to_string())?
    } else {
        tokio::fs::File::create(&part)
            .await
            .map_err(|e| e.to_string())?
    };
    let mut downloaded = if append { existing } else { 0 };
    let mut stream = resp.bytes_stream();
    while let Some(item) = stream.next().await {
        if cancel.load(Ordering::Relaxed) {
            return Err("Download cancelled".into());
        }
        let bytes = item.map_err(|e| e.to_string())?;
        file.write_all(&bytes).await.map_err(|e| e.to_string())?;
        hasher.update(&bytes);
        downloaded += bytes.len() as u64;
        on_progress(downloaded, total);
    }
    file.flush().await.map_err(|e| e.to_string())?;
    drop(file);
    let digest = hex::encode(hasher.finalize());
    if verify_sha && !digest.eq_ignore_ascii_case(FILLER_MODEL_SHA256) {
        let _ = tokio::fs::remove_file(&part).await;
        return Err(format!(
            "Filler model checksum mismatch (got {digest}). Please retry the download."
        ));
    }
    crate::media::replace_file_atomic(&part, &dest)?;
    Ok(dest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_zip_entry_rejects_zip_slip_and_accepts_safe_paths() {
        assert_eq!(
            validate_zip_entry_path("audiocpp_cli.exe").unwrap(),
            PathBuf::from("audiocpp_cli.exe")
        );
        assert_eq!(
            validate_zip_entry_path("model_specs/sidon.json").unwrap(),
            PathBuf::from("model_specs").join("sidon.json")
        );
        assert_eq!(
            validate_zip_entry_path("./cudart64_12.dll").unwrap(),
            PathBuf::from("cudart64_12.dll")
        );
        assert!(validate_zip_entry_path("../evil.dll").is_err());
        assert!(validate_zip_entry_path("foo/../../evil.dll").is_err());
        assert!(validate_zip_entry_path(r"foo\..\..\evil.dll").is_err());
        assert!(validate_zip_entry_path("/etc/passwd").is_err());
        assert!(validate_zip_entry_path(r"\Windows\System32\evil.dll").is_err());
        assert!(validate_zip_entry_path("C:/Windows/evil.dll").is_err());
        assert!(validate_zip_entry_path(r"D:\evil.dll").is_err());
        assert!(validate_zip_entry_path("").is_err());
    }

    #[test]
    fn cuda_removable_only_for_user_install_dir() {
        let root = std::env::temp_dir().join(format!("ap_cuda_rem_{}", uuid::Uuid::new_v4()));
        let user_dir = root.join("AudioPolish").join("bin").join("cuda");
        let dev_dir = root.join("spike").join("bench").join("audiocpp_cuda");
        let sibling_dir = root.join("AudioPolish").join("bin").join("cuda_other");
        std::fs::create_dir_all(&user_dir).unwrap();
        std::fs::create_dir_all(&dev_dir).unwrap();
        std::fs::create_dir_all(&sibling_dir).unwrap();

        let user_exe = user_dir.join("audiocpp_cli.exe");
        let dev_exe = dev_dir.join("audiocpp_cli.exe");
        let sibling_exe = sibling_dir.join("audiocpp_cli.exe");
        std::fs::write(&user_exe, b"").unwrap();
        std::fs::write(&dev_exe, b"").unwrap();
        std::fs::write(&sibling_exe, b"").unwrap();

        assert!(is_cuda_path_removable(Some(&user_exe), Some(&user_dir)));
        assert!(!is_cuda_path_removable(Some(&dev_exe), Some(&user_dir)));
        assert!(!is_cuda_path_removable(Some(&sibling_exe), Some(&user_dir)));
        assert!(!is_cuda_path_removable(None, Some(&user_dir)));
        assert!(!is_cuda_path_removable(Some(&user_exe), None));

        let _ = std::fs::remove_dir_all(&root);
    }
}
