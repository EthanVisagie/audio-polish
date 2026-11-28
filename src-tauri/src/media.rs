use crate::engine::ActiveJobHandle;
use crate::models::{find_ffmpeg, find_ffprobe};
use crate::types::{ExportSettings, OutputLocationMode, ScanResult, ScannedFile};
use regex::Regex;
use serde_json::Value;
use std::{
    cmp::Ordering,
    collections::HashSet,
    fs,
    io::Read,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{atomic::Ordering as AtomicOrdering, OnceLock},
    time::Duration,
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
    "mp4", "mov", "mkv", "mxf", "webm", "wav", "flac", "aiff", "aif", "mp3", "m4a",
];
pub const RAW_EXTENSIONS: &[&str] = &["braw", "r3d"];
pub const MAX_SCAN_FILES: usize = 500;
pub const FASTSTART_MAX_SOURCE_BYTES: u64 = 150 * 1024 * 1024; // 150 MB
const MAX_SCAN_DEPTH: usize = 8;
const MAX_VISITED_ENTRIES: usize = 25_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AacEncoderChoice {
    MediaFoundation,
    AudioToolbox,
    NativeFast,
}

/// Parse audio encoder names from `ffmpeg -hide_banner -encoders` output.
pub fn parse_ffmpeg_audio_encoders(output: &str) -> HashSet<String> {
    let mut encoders = HashSet::new();
    let mut in_table = false;
    for line in output.lines() {
        let trimmed = line.trim();
        if !in_table {
            if trimmed.starts_with("------") {
                in_table = true;
            }
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(flags) = parts.next() else {
            continue;
        };
        let Some(name) = parts.next() else {
            continue;
        };
        if flags.starts_with('A') {
            encoders.insert(name.to_string());
        }
    }
    encoders
}

fn available_ffmpeg_audio_encoders(exe: &Path) -> HashSet<String> {
    static ENCODERS: OnceLock<parking_lot::Mutex<Option<(PathBuf, HashSet<String>)>>> =
        OnceLock::new();
    let cache = ENCODERS.get_or_init(|| parking_lot::Mutex::new(None));
    {
        let guard = cache.lock();
        if let Some((cached_exe, encoders)) = guard.as_ref() {
            if cached_exe == exe {
                return encoders.clone();
            }
        }
    }
    let Ok(out) = command_hidden(&mut Command::new(exe))
        .args(["-hide_banner", "-encoders"])
        .output()
    else {
        return HashSet::new();
    };
    if !out.status.success() {
        return HashSet::new();
    }
    let parsed = parse_ffmpeg_audio_encoders(&String::from_utf8_lossy(&out.stdout));
    if !parsed.is_empty() {
        *cache.lock() = Some((exe.to_path_buf(), parsed.clone()));
    }
    parsed
}

/// Choose the fastest safe AAC encoder for the current OS based on probed FFmpeg encoders.
pub fn select_aac_encoder(os: &str, available: &HashSet<String>) -> AacEncoderChoice {
    match os {
        "windows" if available.contains("aac_mf") => AacEncoderChoice::MediaFoundation,
        "macos" if available.contains("aac_at") => AacEncoderChoice::AudioToolbox,
        _ => AacEncoderChoice::NativeFast,
    }
}

/// Return FFmpeg audio codec flags for the chosen AAC encoder (for stream `a:0`).
pub fn aac_encoder_args(choice: AacEncoderChoice) -> &'static [&'static str] {
    match choice {
        AacEncoderChoice::MediaFoundation => &["-c:a:0", "aac_mf", "-b:a:0", "192k"],
        AacEncoderChoice::AudioToolbox => &["-c:a:0", "aac_at", "-b:a:0", "320k"],
        AacEncoderChoice::NativeFast => &["-c:a:0", "aac", "-aac_coder", "fast", "-b:a:0", "320k"],
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoEncoderChoice {
    Nvenc,
    VideoToolbox,
    Libx264,
}

/// Parse video encoder names from `ffmpeg -hide_banner -encoders` output.
pub fn parse_ffmpeg_video_encoders(output: &str) -> HashSet<String> {
    let mut encoders = HashSet::new();
    let mut in_table = false;
    for line in output.lines() {
        let trimmed = line.trim();
        if !in_table {
            if trimmed.starts_with("------") {
                in_table = true;
            }
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(flags) = parts.next() else {
            continue;
        };
        let Some(name) = parts.next() else {
            continue;
        };
        if flags.starts_with('V') {
            encoders.insert(name.to_string());
        }
    }
    encoders
}

fn available_ffmpeg_video_encoders(exe: &Path) -> HashSet<String> {
    static ENCODERS: OnceLock<parking_lot::Mutex<Option<(PathBuf, HashSet<String>)>>> =
        OnceLock::new();
    let cache = ENCODERS.get_or_init(|| parking_lot::Mutex::new(None));
    {
        let guard = cache.lock();
        if let Some((cached_exe, encoders)) = guard.as_ref() {
            if cached_exe == exe {
                return encoders.clone();
            }
        }
    }
    let Ok(out) = command_hidden(&mut Command::new(exe))
        .args(["-hide_banner", "-encoders"])
        .output()
    else {
        return HashSet::new();
    };
    if !out.status.success() {
        return HashSet::new();
    }
    let parsed = parse_ffmpeg_video_encoders(&String::from_utf8_lossy(&out.stdout));
    if !parsed.is_empty() {
        *cache.lock() = Some((exe.to_path_buf(), parsed.clone()));
    }
    parsed
}

pub fn select_video_encoder(os: &str, available: &HashSet<String>) -> VideoEncoderChoice {
    match os {
        "windows" | "linux" if available.contains("h264_nvenc") => VideoEncoderChoice::Nvenc,
        "macos" if available.contains("h264_videotoolbox") => VideoEncoderChoice::VideoToolbox,
        _ => VideoEncoderChoice::Libx264,
    }
}

pub fn video_encoder_args(choice: VideoEncoderChoice) -> &'static [&'static str] {
    match choice {
        VideoEncoderChoice::Nvenc => &["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19", "-pix_fmt", "yuv420p"],
        VideoEncoderChoice::VideoToolbox => &["-c:v", "h264_videotoolbox", "-q:v", "65", "-pix_fmt", "yuv420p"],
        VideoEncoderChoice::Libx264 => &["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p"],
    }
}

/// Build an FFmpeg `-filter_complex_script` that trims and concatenates video (and optionally original
/// audio for dual-track NLE exports) to match exact `keep_segments` timestamps.
pub fn build_tight_cut_filter_script(
    segments: &[(f64, f64)],
    include_orig_audio: bool,
) -> String {
    let mut out = String::new();
    let n = segments.len();
    for (i, (s, e)) in segments.iter().enumerate() {
        out.push_str(&format!(
            "[0:v]trim=start={s:.6}:end={e:.6},setpts=PTS-STARTPTS[v{i}];\n"
        ));
    }
    for i in 0..n {
        out.push_str(&format!("[v{i}]"));
    }
    out.push_str(&format!("concat=n={n}:v=1:a=0[vout]"));

    if include_orig_audio {
        out.push_str(";\n");
        for (i, (s, e)) in segments.iter().enumerate() {
            out.push_str(&format!(
                "[0:a:0]atrim=start={s:.6}:end={e:.6},asetpts=PTS-STARTPTS[oa{i}];\n"
            ));
        }
        for i in 0..n {
            out.push_str(&format!("[oa{i}]"));
        }
        out.push_str(&format!("concat=n={n}:v=0:a=1[oaout]"));
    }
    out.push('\n');
    out
}

/// Only apply `-movflags +faststart` to MP4 outputs when the source video is under 150 MB,
/// avoiding a second full-file write on multi-GB NLE source footage.
pub fn should_use_faststart(extension: &str, source_size_bytes: Option<u64>) -> bool {
    extension.eq_ignore_ascii_case("mp4")
        && source_size_bytes.map_or(true, |sz| sz < FASTSTART_MAX_SOURCE_BYTES)
}

pub fn path_dedupe_key(p: &str) -> String {
    #[cfg(windows)]
    {
        p.replace('/', r"\").to_lowercase()
    }
    #[cfg(target_os = "macos")]
    {
        p.to_lowercase()
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        p.to_string()
    }
}

pub fn paths_equal(a: &str, b: &str) -> bool {
    path_dedupe_key(a) == path_dedupe_key(b)
}

/// Natural sort comparison: digit runs compared numerically, non-digit runs case-insensitively.
pub fn natural_cmp(a: &str, b: &str) -> Ordering {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut ai = 0;
    let mut bi = 0;

    while ai < ab.len() && bi < bb.len() {
        let a_digit = ab[ai].is_ascii_digit();
        let b_digit = bb[bi].is_ascii_digit();
        if a_digit && b_digit {
            let a_start = ai;
            while ai < ab.len() && ab[ai].is_ascii_digit() {
                ai += 1;
            }
            let b_start = bi;
            while bi < bb.len() && bb[bi].is_ascii_digit() {
                bi += 1;
            }
            let a_num = &a[a_start..ai];
            let b_num = &b[b_start..bi];
            let a_trim = a_num.trim_start_matches('0');
            let b_trim = b_num.trim_start_matches('0');
            let ord = a_trim
                .len()
                .cmp(&b_trim.len())
                .then_with(|| a_trim.cmp(b_trim));
            if ord != Ordering::Equal {
                return ord;
            }
        } else {
            let ac = a[ai..].chars().next().unwrap();
            let bc = b[bi..].chars().next().unwrap();
            ai += ac.len_utf8();
            bi += bc.len_utf8();
            let ord = ac.to_lowercase().cmp(bc.to_lowercase());
            if ord != Ordering::Equal {
                return ord;
            }
        }
    }

    (ab.len() - ai)
        .cmp(&(bb.len() - bi))
        .then_with(|| a.cmp(b))
}

fn cleaned_stem_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)_cleaned(_\d+)?$").expect("valid cleaned stem regex"))
}

fn is_skipped_dir_name(name: &str) -> bool {
    name.starts_with('.')
        || name.eq_ignore_ascii_case("$RECYCLE.BIN")
        || name.eq_ignore_ascii_case("System Volume Information")
        || name.eq_ignore_ascii_case("Cleaned")
}

fn is_reparse_or_symlink(meta: &fs::Metadata, is_dir: bool) -> bool {
    if meta.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if is_dir && (meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return true;
        }
    }
    #[cfg(not(windows))]
    {
        let _ = is_dir;
    }
    false
}

/// Recursively walk `dir` in natural-sorted per-directory order, bounding memory and visited entries
/// and stopping immediately once `MAX_SCAN_FILES` supported files have been collected.
fn walk_dir_scan(
    dir: &Path,
    depth: usize,
    seen: &mut HashSet<String>,
    visited: &mut usize,
    result: &mut ScanResult,
) {
    if depth > MAX_SCAN_DEPTH || result.truncated || *visited >= MAX_VISITED_ENTRIES {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for entry in rd.flatten() {
        let name_os = entry.file_name();
        let Some(name) = name_os.to_str() else {
            continue;
        };
        if name.starts_with('.') {
            continue;
        }
        entries.push((name.to_string(), entry.path()));
    }
    entries.sort_by(|a, b| natural_cmp(&a.0, &b.0));

    for (name, path) in entries {
        if result.truncated || *visited >= MAX_VISITED_ENTRIES {
            return;
        }
        *visited += 1;
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        let is_dir = meta.is_dir();
        // Recursive walks skip symlinks / NTFS reparse points to prevent cycles and outside traversal.
        if is_reparse_or_symlink(&meta, is_dir) {
            continue;
        }
        if is_dir {
            if is_skipped_dir_name(&name) {
                continue;
            }
            walk_dir_scan(&path, depth + 1, seen, visited, result);
        } else if meta.is_file() {
            let e = ext(&path);
            if RAW_EXTENSIONS.contains(&e.as_str()) {
                result.skipped_raw += 1;
                continue;
            }
            if !SUPPORTED_EXTENSIONS.contains(&e.as_str()) {
                result.skipped_unsupported += 1;
                continue;
            }
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            if cleaned_stem_regex().is_match(stem) {
                result.skipped_cleaned += 1;
                continue;
            }
            let norm_file = normalize_os_path(&path);
            let path_str = norm_file.to_string_lossy().to_string();
            let key = path_dedupe_key(&path_str);
            if !seen.insert(key) {
                continue;
            }
            if result.files.len() >= MAX_SCAN_FILES {
                result.truncated = true;
                return;
            }
            let file_name = norm_file
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("audio")
                .to_string();
            result.files.push(ScannedFile {
                path: path_str,
                file_name,
                extension: e,
                size_bytes: meta.len(),
            });
        }
    }
}

pub fn scan_paths(inputs: &[PathBuf]) -> ScanResult {
    let mut result = ScanResult {
        files: Vec::new(),
        skipped_unsupported: 0,
        skipped_raw: 0,
        skipped_cleaned: 0,
        truncated: false,
    };
    let mut seen: HashSet<String> = HashSet::new();
    let mut visited: usize = 0;

    for input in inputs {
        if result.truncated {
            break;
        }
        let norm = normalize_os_path(input);
        // Intentionally follow explicit user-dropped symlinks (e.g. NAS/editing alias clips or folders),
        // while recursive walks strictly skip symlinks/reparse points via `symlink_metadata` to prevent cycles.
        let Ok(meta) = fs::metadata(&norm) else {
            result.skipped_unsupported += 1;
            continue;
        };

        if meta.is_file() {
            let e = ext(&norm);
            if RAW_EXTENSIONS.contains(&e.as_str()) {
                result.skipped_raw += 1;
                continue;
            }
            if !SUPPORTED_EXTENSIONS.contains(&e.as_str()) {
                result.skipped_unsupported += 1;
                continue;
            }
            let path_str = norm.to_string_lossy().to_string();
            let key = path_dedupe_key(&path_str);
            if !seen.insert(key) {
                continue;
            }
            if result.files.len() >= MAX_SCAN_FILES {
                result.truncated = true;
                return result;
            }
            let file_name = norm
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("audio")
                .to_string();
            result.files.push(ScannedFile {
                path: path_str,
                file_name,
                extension: e,
                size_bytes: meta.len(),
            });
        } else if meta.is_dir() {
            walk_dir_scan(&norm, 0, &mut seen, &mut visited, &mut result);
        } else {
            result.skipped_unsupported += 1;
        }
    }

    result
}

pub fn unique_path_in(dir: &Path, file_name: &str) -> PathBuf {
    let base = dir.join(file_name);
    if !base.exists() {
        return normalize_os_path(&base);
    }
    let name_path = Path::new(file_name);
    let stem = name_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let extension = name_path.extension().and_then(|s| s.to_str());

    for n in 2..10000 {
        let candidate_name = match extension {
            Some(e) if !e.is_empty() => format!("{stem}_{n}.{e}"),
            _ => format!("{stem}_{n}"),
        };
        let p = dir.join(candidate_name);
        if !p.exists() {
            return normalize_os_path(&p);
        }
    }
    let fallback = match extension {
        Some(e) if !e.is_empty() => format!("{stem}_{}.{e}", Uuid::new_v4()),
        _ => format!("{stem}_{}", Uuid::new_v4()),
    };
    normalize_os_path(&dir.join(fallback))
}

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

fn run_ffmpeg_cancellable(
    c: &mut Command,
    job: Option<&ActiveJobHandle>,
) -> Result<(), String> {
    command_hidden(c)
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    if let Some(handle) = job {
        if handle.cancel.load(AtomicOrdering::Relaxed) {
            return Err("Cancelled".into());
        }
        let mut child = c.spawn().map_err(|e| e.to_string())?;
        *handle.child_pid.lock() = Some(child.id());
        let stderr_reader = child.stderr.take().map(|mut err| {
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let _ = err.read_to_end(&mut buf);
                String::from_utf8_lossy(&buf).into_owned()
            })
        });
        let mut cancelled = false;
        let status = loop {
            if handle.cancel.load(AtomicOrdering::Relaxed) {
                handle.request_cancel();
                cancelled = true;
                break child.wait();
            }
            match child.try_wait() {
                Ok(Some(st)) => break Ok(st),
                Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                Err(e) => break Err(e),
            }
        };
        *handle.child_pid.lock() = None;
        let stderr_text = stderr_reader
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        if cancelled {
            Err("Cancelled".into())
        } else {
            match status {
                Ok(st) if st.success() => Ok(()),
                Ok(_) => Err(stderr_text),
                Err(e) => Err(e.to_string()),
            }
        }
    } else {
        c.output().map_err(|e| e.to_string()).and_then(|o| {
            if o.status.success() {
                Ok(())
            } else {
                Err(String::from_utf8_lossy(&o.stderr).into_owned())
            }
        })
    }
}

/// Resample a mono WAV via FFmpeg's linear-phase `soxr` resampler into float32 PCM WAV,
/// honoring cancellation on `job`.
pub fn resample_wav_soxr(
    input_wav: &Path,
    output_wav: &Path,
    target_sr: u32,
    job: Option<&ActiveJobHandle>,
) -> Result<(), String> {
    let exe = find_ffmpeg().ok_or("ffmpeg was not found")?;
    let filter = format!("aresample=resampler=soxr:osr={target_sr}");
    let mut c = Command::new(exe);
    c.args(["-v", "error", "-i"])
        .arg(input_wav)
        .args(["-vn", "-af", &filter, "-ac", "1", "-c:a", "pcm_f32le", "-y"])
        .arg(output_wav);
    run_ffmpeg_cancellable(&mut c, job)
}

struct ScopedTempFile(PathBuf);
impl Drop for ScopedTempFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_export_attempt(
    exe: &Path,
    source: &Path,
    cleaned_wav: &Path,
    probed: &ProbedMedia,
    settings: &ExportSettings,
    extension: &str,
    filter: &str,
    aac_choice: AacEncoderChoice,
    video_choice: Option<VideoEncoderChoice>,
    filter_script_path: Option<&Path>,
    use_faststart: bool,
    tmp: &Path,
    job: Option<&ActiveJobHandle>,
) -> Result<(), String> {
    let mut c = Command::new(exe);
    c.args(["-i"]).arg(source).args(["-i"]).arg(cleaned_wav);
    if probed.is_video && !settings.wav_only {
        if let Some(script_path) = filter_script_path {
            let vc = video_choice.unwrap_or(VideoEncoderChoice::Libx264);
            c.arg("-filter_complex_script")
                .arg(script_path)
                .args(["-map_metadata", "0", "-map", "[vout]", "-map", "1:a"]);
            if settings.dual_track {
                c.args(["-map", "[oaout]"]);
            }
            c.args(video_encoder_args(vc));
            c.args(["-filter:a:0", filter]);
            if extension == "mp4" || (extension == "mov" && !is_mov_safe_video_codec(probed.video_codec.as_deref())) {
                c.args(aac_encoder_args(aac_choice));
                if settings.dual_track {
                    // Filtered secondary track cannot use stream copy; encode cleanly alongside a:0
                    match aac_choice {
                        AacEncoderChoice::MediaFoundation => c.args(["-c:a:1", "aac_mf", "-b:a:1", "192k"]),
                        AacEncoderChoice::AudioToolbox => c.args(["-c:a:1", "aac_at", "-b:a:1", "320k"]),
                        AacEncoderChoice::NativeFast => c.args(["-c:a:1", "aac", "-aac_coder", "fast", "-b:a:1", "320k"]),
                    };
                }
                if extension == "mp4" && use_faststart {
                    c.args(["-movflags", "+faststart"]);
                }
            } else {
                c.args(["-c:a:0", "pcm_s24le"]);
                if settings.dual_track {
                    c.args(["-c:a:1", "pcm_s24le"]);
                }
            }
        } else {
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
            c.args(["-filter:a:0", filter]);
            if extension == "mp4" {
                c.args(aac_encoder_args(aac_choice));
                if use_faststart {
                    c.args(["-movflags", "+faststart"]);
                }
            } else if extension == "mov" && !is_mov_safe_video_codec(probed.video_codec.as_deref()) {
                c.args(aac_encoder_args(aac_choice));
            } else {
                c.args(["-c:a:0", "pcm_s24le"]);
            }
            if settings.dual_track {
                c.args(["-c:a:1", "copy"]);
            }
        }
    } else {
        c.args(["-map", "1:a", "-af", filter, "-c:a", "pcm_s24le", "-ar", "48000"]);
    }
    c.args(["-y"]).arg(tmp);
    run_ffmpeg_cancellable(&mut c, job)
}

pub fn export_final_media(
    source: &Path,
    cleaned_wav: &Path,
    probed: &ProbedMedia,
    settings: &ExportSettings,
    out_path: &Path,
    video_keep_segments: Option<&[(f64, f64)]>,
    job: Option<&ActiveJobHandle>,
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

    let cut_video_segments = if probed.is_video && !settings.wav_only {
        video_keep_segments.filter(|s| !s.is_empty())
    } else {
        None
    };

    let _script_guard = if let Some(segs) = cut_video_segments {
        let script_path = std::env::temp_dir().join(format!("ap_cut_{}.fc.txt", Uuid::new_v4()));
        let script_body = build_tight_cut_filter_script(segs, settings.dual_track);
        fs::write(&script_path, script_body).map_err(|e| e.to_string())?;
        Some(ScopedTempFile(script_path))
    } else {
        None
    };
    let script_ref = _script_guard.as_ref().map(|g| g.0.as_path());

    let uses_aac = probed.is_video
        && !settings.wav_only
        && (extension == "mp4"
            || (extension == "mov" && !is_mov_safe_video_codec(probed.video_codec.as_deref())));
    let source_size = fs::metadata(source).ok().map(|m| m.len());
    let use_faststart = should_use_faststart(&extension, source_size);
    let primary_aac = if uses_aac {
        let encoders = available_ffmpeg_audio_encoders(&exe);
        select_aac_encoder(std::env::consts::OS, &encoders)
    } else {
        AacEncoderChoice::NativeFast
    };
    let primary_video = if script_ref.is_some() {
        let venc = available_ffmpeg_video_encoders(&exe);
        Some(select_video_encoder(std::env::consts::OS, &venc))
    } else {
        None
    };

    let mut result = run_export_attempt(
        &exe,
        source,
        cleaned_wav,
        probed,
        settings,
        &extension,
        &filter,
        primary_aac,
        primary_video,
        script_ref,
        use_faststart,
        &tmp,
        job,
    );

    let was_cancelled = job.map_or(false, |h| h.cancel.load(AtomicOrdering::Relaxed));
    let can_fallback_video = primary_video.map_or(false, |v| v != VideoEncoderChoice::Libx264);
    let can_fallback_aac = uses_aac && primary_aac != AacEncoderChoice::NativeFast;
    if result.is_err() && !was_cancelled && (can_fallback_video || can_fallback_aac) {
        let _ = fs::remove_file(&tmp);
        result = run_export_attempt(
            &exe,
            source,
            cleaned_wav,
            probed,
            settings,
            &extension,
            &filter,
            AacEncoderChoice::NativeFast,
            if script_ref.is_some() { Some(VideoEncoderChoice::Libx264) } else { None },
            script_ref,
            use_faststart,
            &tmp,
            job,
        );
    }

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
            models_dir: String::new(),
            ..ExportSettings::default()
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

    #[test]
    fn natural_cmp_orders_numbers_and_ignores_case() {
        assert_eq!(natural_cmp("clip2.wav", "clip10.wav"), Ordering::Less);
        assert_eq!(natural_cmp("Clip2.wav", "clip10.wav"), Ordering::Less);
        assert_eq!(natural_cmp("CLIP10.wav", "clip2.wav"), Ordering::Greater);
        assert_eq!(natural_cmp("cam2/take1.mov", "cam10/take1.mov"), Ordering::Less);
        assert_eq!(natural_cmp("cam1/take2.mov", "cam1/take10.mov"), Ordering::Less);
        assert_eq!(natural_cmp("file_001.wav", "file_2.wav"), Ordering::Less);
    }

    #[test]
    fn scan_paths_filters_sorts_dedupes_and_truncates() {
        let d = std::env::temp_dir().join(format!("ap-scan-{}", Uuid::new_v4()));
        let sub = d.join("nested");
        let cleaned_dir = d.join("Cleaned");
        let hidden_dir = d.join(".hidden");
        fs::create_dir_all(&sub).unwrap();
        fs::create_dir_all(&cleaned_dir).unwrap();
        fs::create_dir_all(&hidden_dir).unwrap();

        fs::write(d.join("clip10.wav"), b"1").unwrap();
        fs::write(d.join("clip2.wav"), b"2").unwrap();
        fs::write(d.join("raw.braw"), b"3").unwrap();
        fs::write(d.join("notes.txt"), b"4").unwrap();
        fs::write(d.join("take_cleaned.wav"), b"5").unwrap();
        let explicit_cleaned = d.join("x_cleaned_2.wav");
        fs::write(&explicit_cleaned, b"6").unwrap();
        fs::write(sub.join("a.aif"), b"7").unwrap();
        fs::write(cleaned_dir.join("inside_cleaned.wav"), b"8").unwrap();
        fs::write(hidden_dir.join("secret.wav"), b"9").unwrap();

        // Folder scan: skips Cleaned/, .hidden/, *_cleaned*, counts .braw & .txt, sorts naturally
        let res = scan_paths(std::slice::from_ref(&d));
        let names: Vec<&str> = res.files.iter().map(|f| f.file_name.as_str()).collect();
        assert_eq!(names, vec!["clip2.wav", "clip10.wav", "a.aif"]);
        assert_eq!(res.skipped_raw, 1);
        assert_eq!(res.skipped_cleaned, 2);
        assert_eq!(res.skipped_unsupported, 1);
        assert!(!res.truncated);

        // Explicit _cleaned file IS kept, and duplicates are deduped
        let res2 = scan_paths(&[explicit_cleaned.clone(), explicit_cleaned.clone(), d.clone()]);
        assert_eq!(res2.files[0].file_name, "x_cleaned_2.wav");
        assert_eq!(res2.files.len(), 4);

        // 501-file cap sets truncated = true and returns exactly 500
        let cap_dir = d.join("many");
        fs::create_dir_all(&cap_dir).unwrap();
        for i in 0..501 {
            fs::write(cap_dir.join(format!("c{i}.wav")), b"").unwrap();
        }
        let res_cap = scan_paths(&[cap_dir]);
        assert_eq!(res_cap.files.len(), MAX_SCAN_FILES);
        assert!(res_cap.truncated);
        assert_eq!(res_cap.files[0].file_name, "c0.wav");
        assert_eq!(res_cap.files[2].file_name, "c2.wav");
        assert_eq!(res_cap.files[10].file_name, "c10.wav");

        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn unique_path_in_increments_suffix() {
        let d = std::env::temp_dir().join(format!("ap-uniq-{}", Uuid::new_v4()));
        fs::create_dir_all(&d).unwrap();

        let p1 = unique_path_in(&d, "a.wav");
        assert_eq!(p1.file_name().unwrap(), "a.wav");
        fs::write(&p1, b"").unwrap();

        let p2 = unique_path_in(&d, "a.wav");
        assert_eq!(p2.file_name().unwrap(), "a_2.wav");
        fs::write(&p2, b"").unwrap();

        let p3 = unique_path_in(&d, "a.wav");
        assert_eq!(p3.file_name().unwrap(), "a_3.wav");

        let _ = fs::remove_dir_all(d);
    }

    #[test]
    fn faststart_threshold_skips_large_mp4_and_non_mp4() {
        assert!(should_use_faststart("mp4", Some(10 * 1024 * 1024)));
        assert!(should_use_faststart("MP4", Some(FASTSTART_MAX_SOURCE_BYTES - 1)));
        assert!(!should_use_faststart("mp4", Some(FASTSTART_MAX_SOURCE_BYTES)));
        assert!(!should_use_faststart("mp4", Some(2_890 * 1024 * 1024)));
        assert!(!should_use_faststart("mov", Some(10 * 1024 * 1024)));
        assert!(!should_use_faststart("wav", Some(1024)));
    }

    #[test]
    fn aac_encoder_selection_and_args_match_platform_and_fallback() {
        let sample_encoders = "\
Encoders:
 V..... = Video
 A..... = Audio
 ------
 V....D libx264              H.264
 A....D aac                  AAC (Advanced Audio Coding)
 A....D aac_mf               AAC via MediaFoundation (codec aac)
 A....D aac_at               aac (AudioToolbox)
";
        let parsed = parse_ffmpeg_audio_encoders(sample_encoders);
        assert!(parsed.contains("aac"));
        assert!(parsed.contains("aac_mf"));
        assert!(parsed.contains("aac_at"));
        assert!(!parsed.contains("libx264"));

        assert_eq!(
            select_aac_encoder("windows", &parsed),
            AacEncoderChoice::MediaFoundation
        );
        assert_eq!(
            select_aac_encoder("macos", &parsed),
            AacEncoderChoice::AudioToolbox
        );
        assert_eq!(
            select_aac_encoder("linux", &parsed),
            AacEncoderChoice::NativeFast
        );

        let empty = HashSet::new();
        assert_eq!(
            select_aac_encoder("windows", &empty),
            AacEncoderChoice::NativeFast
        );
        assert_eq!(
            select_aac_encoder("macos", &empty),
            AacEncoderChoice::NativeFast
        );

        assert_eq!(
            aac_encoder_args(AacEncoderChoice::MediaFoundation),
            &["-c:a:0", "aac_mf", "-b:a:0", "192k"]
        );
        assert_eq!(
            aac_encoder_args(AacEncoderChoice::AudioToolbox),
            &["-c:a:0", "aac_at", "-b:a:0", "320k"]
        );
        assert_eq!(
            aac_encoder_args(AacEncoderChoice::NativeFast),
            &["-c:a:0", "aac", "-aac_coder", "fast", "-b:a:0", "320k"]
        );
    }

    #[test]
    fn video_encoder_selection_and_tight_cut_filter_script() {
        let sample = "Encoders:
 V..... = Video
 ------
 V....D libx264              H.264
 V....D h264_nvenc           NVIDIA NVENC H.264
 V....D h264_videotoolbox    VideoToolbox H.264
";
        let parsed = parse_ffmpeg_video_encoders(sample);
        assert_eq!(select_video_encoder("windows", &parsed), VideoEncoderChoice::Nvenc);
        assert_eq!(select_video_encoder("macos", &parsed), VideoEncoderChoice::VideoToolbox);
        assert_eq!(select_video_encoder("windows", &HashSet::new()), VideoEncoderChoice::Libx264);

        let script = build_tight_cut_filter_script(&[(0.0, 2.5), (3.1, 8.0)], false);
        assert!(script.contains("[0:v]trim=start=0.000000:end=2.500000,setpts=PTS-STARTPTS[v0];"));
        assert!(script.contains("[v0][v1]concat=n=2:v=1:a=0[vout]"));
        assert!(!script.contains("[oaout]"));

        let dual = build_tight_cut_filter_script(&[(0.0, 2.5), (3.1, 8.0)], true);
        assert!(dual.contains("[0:a:0]atrim=start=0.000000:end=2.500000,asetpts=PTS-STARTPTS[oa0];"));
        assert!(dual.contains("[oa0][oa1]concat=n=2:v=0:a=1[oaout]"));
    }
}
