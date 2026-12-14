// Tauri の外枠：Python の計算サーバー（ovl_ssl.server）を子プロセスで起動し、
// 起動を待ってから画面を http://127.0.0.1:8765/ に切り替える。終了時にサーバーを止める。
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::{Manager, RunEvent};

const PORT: u16 = 8765;
const STARTUP_TIMEOUT_SECS: u64 = 120;
const SEARCH_PARENT_LEVELS: usize = 5;

struct Backend(Mutex<Option<Child>>);

/// プロジェクトフォルダ（src/ovl_ssl がある場所）を探す。
/// 環境変数 OVL_APP_DIR があればそれを使い、なければ exe の場所から親フォルダを順に探す。
fn find_app_dir() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("OVL_APP_DIR") {
        return Some(PathBuf::from(dir));
    }
    let exe = std::env::current_exe().ok()?;
    exe.ancestors()
        .take(SEARCH_PARENT_LEVELS + 1)
        .find(|p| p.join("src").join("ovl_ssl").is_dir())
        .map(Path::to_path_buf)
}

/// 使う python：環境変数 OVL_PYTHON → プロジェクトの .venv → PATH 上の python
fn find_python(app_dir: &Path) -> PathBuf {
    if let Ok(p) = std::env::var("OVL_PYTHON") {
        return PathBuf::from(p);
    }
    let venv = if cfg!(windows) {
        app_dir.join(".venv").join("Scripts").join("python.exe")
    } else {
        app_dir.join(".venv").join("bin").join("python")
    };
    if venv.is_file() { venv } else { PathBuf::from("python") }
}

fn start_backend() -> Result<Child, String> {
    let app_dir = find_app_dir().ok_or("プロジェクトフォルダが見つかりません（環境変数 OVL_APP_DIR を設定してください）")?;
    let python = find_python(&app_dir);
    let mut cmd = Command::new(&python);
    cmd.args(["-m", "ovl_ssl.server", "--port", &PORT.to_string()])
        .current_dir(&app_dir)
        .env("PYTHONPATH", app_dir.join("src"));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000; // 黒いコンソール画面を出さない
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.spawn().map_err(|e| format!("Python を起動できません（{}）: {}", python.display(), e))
}

fn wait_for_port() -> bool {
    let addr: SocketAddr = ([127, 0, 0, 1], PORT).into();
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(STARTUP_TIMEOUT_SECS) {
        if TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    false
}

fn show_error(window: &tauri::WebviewWindow, message: &str) {
    let text = message.replace('\\', "\\\\").replace('\'', "\\'");
    let _ = window.eval(&format!("document.getElementById('err').textContent = 'エラー: {}';", text));
}

fn main() {
    let app = tauri::Builder::default()
        .manage(Backend(Mutex::new(None)))
        .setup(|app| {
            let window = app.get_webview_window("main").expect("main window");
            match start_backend() {
                Ok(child) => {
                    *app.state::<Backend>().0.lock().unwrap() = Some(child);
                    std::thread::spawn(move || {
                        if wait_for_port() {
                            let url = format!("http://127.0.0.1:{}/", PORT).parse().unwrap();
                            if let Err(e) = window.navigate(url) {
                                show_error(&window, &e.to_string());
                            }
                        } else {
                            show_error(&window, "計算サーバーが時間内に起動しませんでした。README の手順で Python 環境を確認してください。");
                        }
                    });
                }
                Err(message) => {
                    // 読み込み画面の表示を待ってからエラーを書く
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(1500));
                        show_error(&window, &message);
                    });
                }
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("Tauri アプリを起動できませんでした");

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            if let Some(mut child) = handle.state::<Backend>().0.lock().unwrap().take() {
                let _ = child.kill();
            }
        }
    });
}
