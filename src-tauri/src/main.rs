// Tauri の外枠：計算サーバーを子プロセスで起動し、起動を待ってから画面を表示する。終了時にサーバーを止める。
// 配布版は exe と同じ場所の server/ にある実行ファイル（Python の導入は不要）、開発版は .venv の Python を使う。
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::{Manager, RunEvent};

const DEFAULT_PORT: u16 = 8765;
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

/// 配布版に同梱した計算サーバー（exe と同じ場所の server/）
fn bundled_server() -> Option<PathBuf> {
    let name = if cfg!(windows) { "ovl-ssl-server.exe" } else { "ovl-ssl-server" };
    let path = std::env::current_exe().ok()?.parent()?.join("server").join(name);
    path.is_file().then_some(path)
}

/// 既定の番号がほかのアプリに使われていれば、空いている番号を使う
fn choose_port() -> u16 {
    let free = |port: u16| TcpListener::bind(("127.0.0.1", port)).and_then(|l| l.local_addr()).map(|a| a.port());
    free(DEFAULT_PORT).or_else(|_| free(0)).unwrap_or(DEFAULT_PORT)
}

fn spawn(mut cmd: Command, name: &Path) -> Result<Child, String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000; // 黒いコンソール画面を出さない
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    cmd.spawn().map_err(|e| format!("計算サーバーを起動できません（{}）: {}", name.display(), e))
}

fn start_backend(port: u16) -> Result<Child, String> {
    if let Some(server) = bundled_server() {
        let mut cmd = Command::new(&server);
        cmd.args(["--port", &port.to_string()]);
        return spawn(cmd, &server);
    }
    let app_dir = find_app_dir().ok_or("プロジェクトフォルダが見つかりません（環境変数 OVL_APP_DIR を設定してください）")?;
    let python = find_python(&app_dir);
    let mut cmd = Command::new(&python);
    cmd.args(["-m", "ovl_ssl.server", "--port", &port.to_string()])
        .current_dir(&app_dir)
        .env("PYTHONPATH", app_dir.join("src"));
    spawn(cmd, &python)
}

fn wait_for_port(port: u16) -> bool {
    let addr: SocketAddr = ([127, 0, 0, 1], port).into();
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
            let port = choose_port();
            match start_backend(port) {
                Ok(child) => {
                    *app.state::<Backend>().0.lock().unwrap() = Some(child);
                    std::thread::spawn(move || {
                        if wait_for_port(port) {
                            let url = format!("http://127.0.0.1:{}/", port).parse().unwrap();
                            if let Err(e) = window.navigate(url) {
                                show_error(&window, &e.to_string());
                            }
                        } else {
                            show_error(&window, "計算サーバーが時間内に起動しませんでした。ドキュメントの OverlaySSLBenchmark フォルダの server.log を確認してください。");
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
