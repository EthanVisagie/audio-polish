use crate::types::{ModelStatus, Preset};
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
    Preset::Enhance => Descriptor { display_name:"Clean & Enhance", subdir:"RE-USE-GGUF", filename:"reuse-f32.gguf", size_mb:38, url:"https://huggingface.co/audio-cpp/RE-USE-GGUF/resolve/main/reuse-f32.gguf" },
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
    if let Ok(x) = std::env::current_dir() {
        c.push(x.join("spike/corpus/neville_60s_48k.wav"));
        c.push(x.join("spike/corpus/neville_10s_48k.wav"));
        if let Some(p) = x.parent() {
            c.push(p.join("spike/corpus/neville_60s_48k.wav"));
            c.push(p.join("spike/corpus/neville_10s_48k.wav"));
        }
    }
    let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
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
