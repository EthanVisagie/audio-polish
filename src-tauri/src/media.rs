use crate::models::{find_ffmpeg, find_ffprobe};
use crate::types::{ExportSettings, OutputLocationMode};
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};
use uuid::Uuid;

#[derive(Debug, Clone)]
pub struct ProbedMedia {
    pub duration_sec: f64,
    pub sample_rate: u32,
    pub channels: u16,
    pub is_video: bool,
    pub video_codec: Option<String>,
    pub extension: String,
}
pub const SUPPORTED_EXTENSIONS: &[&str] = &[
    "mp4", "mov", "mkv", "mxf", "webm", "wav", "flac", "aiff", "mp3", "m4a",
];

/// Normalize a path into a clean OS-native absolute path (resolving `..`, normalizing separators,
/// and stripping Windows `\\?\` verbatim prefixes so Explorer, Win32 Clipboard, and OLE Drag work reliably).
pub fn normalize_os_path(path: &Path) -> PathBuf {
    let resolved = if path.exists() {
        fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
    } else if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        if parent.exists() {
            fs::canonicalize(parent)
                .map(|p| p.join(name))
                .unwrap_or_else(|_| path.to_path_buf())
        } else {
            path.to_path_buf()
        }
    } else {
        path.to_path_buf()
    };
    #[cfg(windows)]
    {
        let s = resolved.to_string_lossy();
        let stripped = s
            .strip_prefix(r"\\?\UNC\")
            .map(|rest| format!(r"\\{rest}"))
            .unwrap_or_else(|| s.strip_prefix(r"\\?\").unwrap_or(&s).to_string());
        let normalized = stripped.replace('/', r"\");
        // Preserve \\?\ verbatim prefix when a Windows path approaches/exceeds MAX_PATH (260 chars)
        if normalized.len() >= 248 && s.starts_with(r"\\?\") {
            PathBuf::from(s.replace('/', r"\"))
        } else {
            PathBuf::from(normalized)
        }
    }
    #[cfg(not(windows))]
    {
        resolved
    }
}
fn command_hidden(c: &mut Command) -> &mut Command {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        c.creation_flags(0x08000000);
    }
    c
}
fn ext(path: &Path) -> String {
    path.extension()
        .and_then(|x| x.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}
pub fn is_mov_safe_video_codec(codec: Option<&str>) -> bool {
    matches!(
        codec.map(|x| x.to_ascii_lowercase()).as_deref(),
        Some("h264" | "hevc" | "h265" | "prores" | "dnxhd" | "mjpeg" | "mpeg4")
    )
}
pub fn probe_media(path: &Path) -> Result<ProbedMedia, String> {
    let e = ext(path);
    if e == "braw" || e == "r3d" {
        return Err("RAW video containers (BRAW/R3D) are not supported in v1.".into());
    }
    if !SUPPORTED_EXTENSIONS.contains(&e.as_str()) {
        return Err(format!("Unsupported media extension: .{e}"));
    }
    let exe = find_ffprobe().ok_or("ffprobe was not found")?;
    let out = command_hidden(&mut Command::new(exe))
        .args([
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
        ])
        .arg(path)
        .output()
        .map_err(|e| e.to_string())?;
    if !out.status.success() {
        return Err(String::from_utf8_lossy(&out.stderr).into_owned());
    }
    let v: Value = serde_json::from_slice(&out.stdout).map_err(|e| e.to_string())?;
    let duration = v["format"]["duration"]
        .as_str()
        .and_then(|x| x.parse().ok())
        .or_else(|| v["format"]["duration"].as_f64())
        .unwrap_or(0.0);
    let streams = v["streams"]
        .as_array()
        .ok_or("ffprobe returned no streams")?;
    let audio = streams.iter().find(|s| s["codec_type"] == "audio");
    let video = streams.iter().find(|s| s["codec_type"] == "video");
    Ok(ProbedMedia {
        duration_sec: duration,
        sample_rate: audio
            .and_then(|s| s["sample_rate"].as_str())
            .and_then(|x| x.parse().ok())
            .unwrap_or(48000),
        channels: audio.and_then(|s| s["channels"].as_u64()).unwrap_or(1) as u16,
        is_video: video.is_some(),
        video_codec: video
            .and_then(|s| s["codec_name"].as_str())
            .map(str::to_string),
        extension: e,
    })
}
pub fn extract_working_wav(
    input: &Path,
    out_wav: &Path,
    start_sec: Option<f64>,
    duration_sec: Option<f64>,
) -> Result<(), String> {
    let exe = find_ffmpeg().ok_or("ffmpeg was not found")?;
    let mut c = Command::new(exe);
    if let Some(s) = start_sec {
        c.arg("-ss").arg(s.to_string());
    }
    c.arg("-i").arg(input);
    if let Some(d) = duration_sec {
        c.arg("-t").arg(d.to_string());
    }
    command_hidden(&mut c)
        .args([
            "-vn",
            "-af",
            "aresample=resampler=soxr:osr=48000",
            "-ac",
            "1",
            "-c:a",
            "pcm_f32le",
            "-y",
        ])
        .arg(out_wav);
    let o = c.output().map_err(|e| e.to_string())?;
    if o.status.success() {
        Ok(())
    } else {
        Err(String::from_utf8_lossy(&o.stderr).into_owned())
    }
}
fn writable(dir: &Path) -> bool {
    if fs::create_dir_all(dir).is_err() {
        return false;
    }
    let p = dir.join(format!(".audiopolish_probe_{}", Uuid::new_v4()));
    match fs::File::create(&p) {
        Ok(_) => {
            let _ = fs::remove_file(p);
            true
        }
        Err(_) => false,
    }
}
pub fn resolve_output_path(
    source: &Path,
    settings: &ExportSettings,
    is_video: bool,
) -> Result<PathBuf, String> {
    let source = normalize_os_path(source);
    let source = source.as_path();
    let output_ext = if settings.wav_only || !is_video {
        "wav".to_string()
    } else {
        ext(source)
    };
    let mut dir = source.parent().unwrap_or(Path::new(".")).to_path_buf();
    if !writable(&dir) {
        dir = dirs::video_dir()
            .or_else(dirs::desktop_dir)
            .ok_or("No writable output directory")?
            .join("Audio Polish");
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    }
    let dir = normalize_os_path(&dir);
    let stem = source
        .file_stem()
        .and_then(|x| x.to_str())
        .unwrap_or("output");
    match settings.output_location {
        OutputLocationMode::CleanedSubfolder => {
            let d = dir.join("Cleaned");
            fs::create_dir_all(&d).map_err(|e| e.to_string())?;
            Ok(normalize_os_path(&d.join(format!("{stem}.{output_ext}"))))
        }
        OutputLocationMode::NextToSource => {
            let base = dir.join(format!("{stem}_cleaned.{output_ext}"));
            if !base.exists() {
                return Ok(normalize_os_path(&base));
            }
            for n in 2..10000 {
                let p = dir.join(format!("{stem}_cleaned_{n}.{output_ext}"));
                if !p.exists() {
                    return Ok(normalize_os_path(&p));
                }
            }
            Err("Could not find an available output filename".into())
        }
    }
}
/// Atomically replace `dst` with `tmp` on both Windows (where `rename` fails if `dst` exists) and Unix.
pub fn replace_file_atomic(tmp: &Path, dst: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        if dst.exists() {
            let backup = dst.with_extension(format!("audiopolish.bak.{}", Uuid::new_v4()));
            if let Err(e) = fs::rename(dst, &backup) {
                let _ = fs::remove_file(tmp);
                return Err(format!("Could not replace existing output file: {e}"));
            }
            match fs::rename(tmp, dst) {
                Ok(()) => {
                    let _ = fs::remove_file(&backup);
                    Ok(())
                }
                Err(e) => {
                    // Restore original file if rename fails
                    let _ = fs::rename(&backup, dst);
                    let _ = fs::remove_file(tmp);
                    Err(e.to_string())
                }
            }
        } else {
            fs::rename(tmp, dst).map_err(|e| {
                let _ = fs::remove_file(tmp);
                e.to_string()
            })
        }
    }
    #[cfg(not(windows))]
    {
        fs::rename(tmp, dst).map_err(|e| {
            let _ = fs::remove_file(tmp);
            e.to_string()
        })
    }
}

pub fn export_final_media(
    source: &Path,
    cleaned_wav: &Path,
    probed: &ProbedMedia,
    settings: &ExportSettings,
    out_path: &Path,
) -> Result<PathBuf, String> {
    let parent = out_path.parent().ok_or("Output has no parent")?;
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let extension = ext(out_path);
    let tmp = parent.join(format!(
        "{}.audiopolish.{}.tmp.{}",
        out_path
            .file_stem()
            .and_then(|x| x.to_str())
            .unwrap_or("output"),
        Uuid::new_v4(),
        extension
    ));
    let exe = find_ffmpeg().ok_or("ffmpeg was not found")?;
    let mut c = Command::new(exe);
    c.args(["-i"]).arg(source).args(["-i"]).arg(cleaned_wav);
    let target_lufs = if settings.target_lufs.is_finite() {
        settings.target_lufs.clamp(-30.0, -6.0)
    } else {
        -14.0
    };
    let filter = if settings.auto_level {
        format!("loudnorm=I={target_lufs:.1}:TP=-1:LRA=11,alimiter=limit=-1dB:attack=5:release=50:level=disabled")
    } else {
        "alimiter=limit=-1dB:attack=5:release=50:level=disabled".to_string()
    };
    if probed.is_video && !settings.wav_only {
        c.args([
            "-c:v",
            "copy",
            "-map_metadata",
            "0",
            "-map",
            "0:v",
            "-map",
            "1:a",
        ]);
        if settings.dual_track {
            c.args(["-map", "0:a:0"]);
        }
        c.args(["-filter:a:0", &filter]);
        if extension == "mp4" {
            c.args(["-c:a:0", "aac", "-b:a:0", "320k", "-movflags", "+faststart"]);
        } else if extension == "mov" && !is_mov_safe_video_codec(probed.video_codec.as_deref()) {
            c.args(["-c:a:0", "aac", "-b:a:0", "320k"]);
        } else {
            c.args(["-c:a:0", "pcm_s24le"]);
        }
        if settings.dual_track {
            c.args(["-c:a:1", "copy"]);
        }
    } else {
        c.args(["-map", "1:a", "-af", &filter, "-c:a", "pcm_s24le", "-ar", "48000"]);
    }
    command_hidden(&mut c).args(["-y"]).arg(&tmp);
    let result = c.output().map_err(|e| e.to_string()).and_then(|o| {
        if o.status.success() {
            Ok(())
        } else {
            Err(String::from_utf8_lossy(&o.stderr).into_owned())
        }
    });
    if let Err(e) = result {
        let _ = fs::remove_file(&tmp);
        return Err(e);
    }
    replace_file_atomic(&tmp, out_path)?;
    Ok(normalize_os_path(out_path))
}
#[cfg(test)]
mod tests {
    use super::*;
    fn settings(m: OutputLocationMode) -> ExportSettings {
        ExportSettings {
            output_location: m,
            auto_level: false,
            target_lufs: -14.0,
            dual_track: false,
            wav_only: false,
            models_dir: String::new(),
        }
    }
    #[test]
    fn codecs() {
        assert!(is_mov_safe_video_codec(Some("h264")));
        assert!(!is_mov_safe_video_codec(Some("av1")));
        assert!(!is_mov_safe_video_codec(None));
    }
    #[test]
    fn paths() {
        let d = std::env::temp_dir().join(format!("ap-{}", Uuid::new_v4()));
        fs::create_dir_all(&d).unwrap();
        let s = d.join("clip.mp4");
        fs::write(&s, b"").unwrap();
        let p = resolve_output_path(&s, &settings(OutputLocationMode::NextToSource), true).unwrap();
        fs::write(&p, b"").unwrap();
        let p2 =
            resolve_output_path(&s, &settings(OutputLocationMode::NextToSource), true).unwrap();
        assert!(p2
            .file_name()
            .unwrap()
            .to_string_lossy()
            .contains("_cleaned_2"));
        let q =
            resolve_output_path(&s, &settings(OutputLocationMode::CleanedSubfolder), true).unwrap();
        assert_eq!(q.file_name().unwrap(), "clip.mp4");
        let _ = fs::remove_dir_all(d);
    }
    #[test]
    fn raw() {
        assert!(probe_media(Path::new("x.braw")).is_err());
    }
    #[test]
    fn normalize_resolves_parent_and_separators() {
        let d = std::env::temp_dir().join(format!("ap-norm-{}", Uuid::new_v4()));
        let sub = d.join("sub");
        fs::create_dir_all(&sub).unwrap();
        let target = d.join("clip.wav");
        fs::write(&target, b"ok").unwrap();
        let messy = sub.join("..").join("clip.wav");
        let clean = normalize_os_path(&messy);
        let s = clean.to_string_lossy();
        assert!(!s.contains(".."), "path should resolve ..: {s}");
        #[cfg(windows)]
        {
            assert!(!s.starts_with(r"\\?\"), "path should not have verbatim prefix: {s}");
            assert!(!s.contains('/'), "path should use backslashes on Windows: {s}");
        }
        assert!(clean.exists());
        let _ = fs::remove_dir_all(d);
    }
}
