"""weyeland の CLI。"""

import functools
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import click

from weyeland import paths

if TYPE_CHECKING:
    from weyeland.camera import Camera
    from weyeland.config import Config
    from weyeland.eyes import EyeModel
    from weyeland.hyprland import Hyprland
    from weyeland.model import GazeModel
    from weyeland.tracker import FaceTracker


@dataclass
class CameraArgs:
    """コマンドラインで指定したカメラの値。None は指定なし (設定ファイルか既定値を使う)"""

    device: str | None
    width: int | None
    height: int | None
    fps: int | None


def _fail(message: str) -> NoReturn:
    click.echo(f"error: {message}", err=True)
    sys.exit(1)


def camera_options[F: Callable[..., Any]](f: F) -> F:
    """カメラの共通オプションを足し、CameraArgs にまとめて `camera` 引数で渡す。"""
    options = [
        click.option(
            "--camera",
            "device",
            help="カメラのデバイス、番号、または動画ファイル  [既定: /dev/video0]",
        ),
        click.option(
            "--width",
            type=click.IntRange(min=1),
            help="取り込む幅  [既定: 設定ファイル、なければ --fps を出せるいちばん大きい解像度]",
        ),
        click.option("--height", type=click.IntRange(min=1), help="取り込む高さ"),
        click.option(
            "--fps", type=click.IntRange(min=1), help="フレームレート  [既定: 30]"
        ),
    ]

    # wraps は __dict__ も写すので、内側で付けた click のオプションも残る
    @functools.wraps(f)
    def wrapper(
        device: str | None,
        width: int | None,
        height: int | None,
        fps: int | None,
        **kw: Any,
    ) -> Any:
        if (width is None) != (height is None):
            _fail("--width と --height は両方指定する")
        return f(camera=CameraArgs(device, width, height, fps), **kw)

    for option in reversed(options):
        wrapper = option(wrapper)
    return wrapper  # type: ignore[return-value]


def _model_path(ctx: click.Context) -> Path:
    path: Path | None = ctx.obj
    return path or paths.gaze_model_path()


def _load_model(path: Path, required: bool) -> "GazeModel | None":
    from weyeland.model import GazeModel

    if path.exists():
        return GazeModel.load(path)
    if required:
        _fail(f"{path} not found; run `weyeland calibrate` first")
    return None


def _load_config(path: Path | None) -> "Config | None":
    """設定ファイルを読む。path を省くと既定の場所のものを、あれば読む。"""
    from weyeland.config import ConfigError, load

    if path is not None and not path.exists():
        _fail(f"{path} not found")
    path = path or paths.config_path()
    if not path.exists():
        return None
    try:
        return load(path)
    except ConfigError as e:
        _fail(str(e))


def _load_eye_model() -> "EyeModel | None":
    from weyeland.eyes import EyeModel

    path = paths.eye_model_path()
    if not path.exists():
        return None
    try:
        return EyeModel.load(path)
    except (ValueError, KeyError) as e:
        click.echo(f"warning: {path}: {e}", err=True)
        return None


def _hyprland(required: bool) -> "Hyprland | None":
    from weyeland.hyprland import Hyprland, HyprlandError

    try:
        return Hyprland()
    except HyprlandError as e:
        if required:
            _fail(str(e))
        click.echo(f"warning: {e}", err=True)
        return None


def _camera_settings(args: CameraArgs, config: "Config | None") -> CameraArgs:
    """コマンドライン、設定ファイルの [camera]、既定値の順に決める。

    解像度は幅と高さを組で決める。どちらにもなければ None (カメラの最大) のまま。
    """
    from weyeland.config import CameraConfig

    c = config.camera if config else CameraConfig()
    device = args.device or c.device or "/dev/video0"
    fps = args.fps or c.fps or 30
    if args.width is not None:
        return CameraArgs(device, args.width, args.height, fps)
    return CameraArgs(device, c.width, c.height, fps)


def _with_camera(
    args: CameraArgs,
    body: "Callable[[Camera, FaceTracker], int]",
    config: "Config | None",
) -> NoReturn:
    """カメラと FaceTracker を開いて body を実行し、その終了コードで終わる。"""
    from weyeland.camera import Camera, CameraError
    from weyeland.tracker import FaceTracker

    a = _camera_settings(args, config)
    assert a.device is not None and a.fps is not None
    try:
        camera = Camera(a.device, a.width, a.height, a.fps)
        click.echo(f"camera: {camera.describe()}", err=True)
        with camera, FaceTracker(paths.face_landmarker_path()) as tracker:
            code = body(camera, tracker)
    except CameraError as e:
        _fail(str(e))
    sys.exit(code)


def _existing_record(path: Path) -> Path:
    if not path.exists():
        raise click.BadParameter(
            f"{path} がありません。RECORD には weyeland run --record FILE で"
            "書き出したファイルを渡してください"
        )
    return path


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.option(
    "--model",
    type=click.Path(path_type=Path, dir_okay=False),
    default=None,
    help=f"視線モデルのパス (既定: {paths.gaze_model_path()})",
)
@click.pass_context
def cli(ctx: click.Context, model: Path | None) -> None:
    """USB カメラで視線を推定し、Hyprland の画面座標に変換する。

    \b
    使い方の流れ:
      1. weyeland preview           顔と目が認識されているか確かめる
      2. weyeland calibrate --all   画面の点を目で追って視線モデルを作る
      3. weyeland check             モデルの精度を確かめる
      4. weyeland run --cursor      視線でカーソルを動かす
         weyeland run --record gaze.jsonl   視線を記録する
      5. weyeland heatmap gaze.jsonl         記録をヒートマップにする

    ジェスチャ (まばたき、ウインク) を使うなら:
      weyeland calibrate-eyes       目の開け閉めの判定を学習する
      ~/.config/weyeland/config.toml にジェスチャごとの動作を書く

    各コマンドの詳細は weyeland COMMAND --help で見られる。
    """
    ctx.obj = model


@cli.command(short_help="顔と目の認識を映像で確かめる")
@camera_options
@click.pass_context
def preview(ctx: click.Context, camera: CameraArgs) -> None:
    """カメラ映像に、顔のランドマークと視線の向きを重ねて表示する。

    キャリブレーションの前に、顔と目が認識されているかを確かめるのに使う。視線モデルがあれば、推定した画面座標も表示する。

    \b
    キー:
      m    左右反転を切り替える
      c    インジケータの中心を今の値に合わせる
      q    終了 (Esc でも可)
    """
    from weyeland import preview as preview_
    from weyeland.gaze import GazeEstimator

    model = _load_model(_model_path(ctx), required=False)
    hypr = _hyprland(required=False)
    config = _load_config(None)

    def body(cam: "Camera", tracker: "FaceTracker") -> int:
        monitors = hypr.monitors() if hypr else []
        estimator = GazeEstimator(model, monitors) if model else None
        gestures = config.gestures if config else None
        return preview_.run(cam, tracker, estimator, gestures, _load_eye_model())

    _with_camera(camera, body, config)


@cli.command(short_help="点を目で追って視線モデルを作る")
@camera_options
@click.option(
    "--grid", type=int, default=3, show_default=True, help="ターゲットを N×N 個並べる"
)
@click.option(
    "--dwell", type=float, default=1.6, show_default=True, help="1 点を見る秒数"
)
@click.option("--reset", is_flag=True, help="これまでのサンプルを消してから始める")
@click.option(
    "--monitor",
    "monitors",
    multiple=True,
    metavar="NAME",
    help="キャリブレーションするモニタ (複数指定可)。既定はフォーカスしているモニタ",
)
@click.option(
    "--all",
    "all_monitors",
    is_flag=True,
    help="すべてのモニタを順にキャリブレーションする",
)
@click.option(
    "--refit",
    is_flag=True,
    help="カメラを使わず、保存済みのサンプルからモデルを学習し直す",
)
@click.pass_context
def calibrate(
    ctx: click.Context,
    camera: CameraArgs,
    grid: int,
    dwell: float,
    reset: bool,
    monitors: tuple[str, ...],
    all_monitors: bool,
    refit: bool,
) -> None:
    """画面に出る点を目で追い、視線モデルを作る。

    モニタに全画面のウィンドウを出し、点を順に表示する。点を見続けている間の特徴量を集めて、視線モデルを学習して保存する。サンプルは追記されるので、モニタごとに分けて実行してもよい。

    \b
    例:
      weyeland calibrate --all              すべてのモニタを順に
      weyeland calibrate --monitor DP-3     指定したモニタだけ
      weyeland calibrate --reset --all      これまでのサンプルを捨ててやり直す
      weyeland calibrate --refit            保存済みのサンプルから学習し直すだけ
    """
    from weyeland import calibrate as calibrate_

    model_path = _model_path(ctx)
    if refit:
        sys.exit(calibrate_.refit(paths.samples_path(), model_path))

    hypr = _hyprland(required=False)
    params = calibrate_.Params(grid=grid, dwell=dwell)
    _with_camera(
        camera,
        lambda cam, tracker: calibrate_.run(
            cam,
            tracker,
            hypr,
            paths.samples_path(),
            model_path,
            params,
            reset,
            monitor_names=list(monitors),
            all_monitors=all_monitors,
        ),
        _load_config(None),
    )


@cli.command("calibrate-eyes", short_help="ウインクやまばたきの判定を学習する")
@camera_options
@click.option(
    "--monitor",
    metavar="NAME",
    help="画面を出すモニタ。既定はフォーカスしているモニタ",
)
@click.option(
    "--rounds",
    type=int,
    default=4,
    show_default=True,
    help="開ける、左、右、両目、を何周するか",
)
@click.option(
    "--skip",
    type=click.Choice(["left", "right", "both"]),
    multiple=True,
    help="記録しない動作。できないとわかっているウインクなど (何度でも指定できる)",
)
def calibrate_eyes(
    camera: CameraArgs, monitor: str | None, rounds: int, skip: tuple[str, ...]
) -> None:
    """画面の指示に従って目を開け閉めし、目が閉じているかの判定を学習する。

    カメラが横にあって顔が斜めに写ると、決め打ちの判定ではウインクがうまく取れない。
    その写り方のまま学習するので、ふだん座る位置と姿勢でやる。1 分ほどかかる。
    うまくできない動作 (片方のウインクなど) は、精度が低ければ自動で使わないことにする。
    結果は run と preview が自動で使う。消せば、決め打ちの判定に戻る。

    \b
    例:
      weyeland calibrate-eyes
      weyeland calibrate-eyes --monitor DP-3 --rounds 6
      weyeland calibrate-eyes --skip right     右のウインクはできないので飛ばす
    """
    from weyeland import calibrate_eyes as calibrate_eyes_

    if set(skip) == {"left", "right", "both"}:
        _fail("--skip: 閉じる動作をすべて飛ばすと、何も学習できない")
    hypr = _hyprland(required=False)
    params = calibrate_eyes_.Params(rounds=rounds, omit=skip)
    _with_camera(
        camera,
        lambda cam, tracker: calibrate_eyes_.run(
            cam, tracker, hypr, paths.eye_model_path(), monitor, params
        ),
        _load_config(None),
    )


@cli.command(short_help="視線モデルの精度を画面で確かめる")
@camera_options
@click.option(
    "--monitor",
    metavar="NAME",
    help="確認画面を出すモニタ。既定はフォーカスしているモニタ",
)
@click.pass_context
def check(ctx: click.Context, camera: CameraArgs, monitor: str | None) -> None:
    """保存済みの視線モデルで、推定した視線の位置を画面に表示する。

    calibrate の最後に出る確認画面だけを、キャリブレーションせずに出す。Space か Esc で終わる。

    \b
    例:
      weyeland check                  フォーカスしているモニタで
      weyeland check --monitor DP-3   指定したモニタで
    """
    from weyeland import calibrate as calibrate_

    model = _load_model(_model_path(ctx), required=True)
    assert model is not None
    hypr = _hyprland(required=False)
    _with_camera(
        camera,
        lambda cam, tracker: calibrate_.check(cam, tracker, hypr, model, monitor),
        _load_config(None),
    )


@cli.command(short_help="視線でカーソル移動、フォーカス切替、記録をする")
@camera_options
@click.option(
    "--min-cutoff",
    type=float,
    default=0.4,
    show_default=True,
    help="平滑化: 静止時のカットオフ周波数 [Hz]。小さいほど滑らか",
)
@click.option(
    "--beta",
    type=float,
    default=0.003,
    show_default=True,
    help="平滑化: 速い動きへの追従の強さ",
)
@click.option(
    "--cursor",
    type=click.Choice(["fixation", "continuous"]),
    is_flag=False,
    flag_value="fixation",
    default=None,
    help="カーソルを動かす。値なしは fixation (注視したときだけ動かす)",
)
@click.option(
    "--focus/--no-focus",
    default=None,
    help="注視したウィンドウにフォーカスを移す  [既定: 設定ファイルの focus.enabled]",
)
@click.option(
    "--focus-dwell",
    type=click.FloatRange(min=0),
    help="同じウィンドウをこの秒数見ていたらフォーカスを移す [秒]  [既定: 0.5]",
)
@click.option(
    "--fixation-radius",
    type=float,
    default=80.0,
    show_default=True,
    help="注視とみなす広がり [論理ピクセル]",
)
@click.option(
    "--print", "print_", is_flag=True, help="視線座標を JSON Lines で stdout に出す"
)
@click.option(
    "--record",
    type=click.Path(path_type=Path, dir_okay=False),
    help="視線座標を JSON Lines で追記する",
)
@click.option(
    "--config",
    "config_name",
    metavar="NAME|PATH",
    default=None,
    help=(
        f"ジェスチャの設定ファイル。名前なら {paths.config_dir()}/NAME.toml、"
        f"/ を含めばそのパス (既定: {paths.config_path()}。なければ使わない)"
    ),
)
@click.pass_context
def run(
    ctx: click.Context,
    camera: CameraArgs,
    min_cutoff: float,
    beta: float,
    cursor: str | None,
    focus: bool | None,
    focus_dwell: float | None,
    fixation_radius: float,
    print_: bool,
    record: Path | None,
    config_name: str | None,
) -> None:
    """視線を推定し続け、カーソル移動、フォーカス切替、記録をする。

    --cursor、--focus、--print、--record のどれかを付けて使う。設定ファイルがあれば、まばたきやウインクのジェスチャで、フォーカス中のウィンドウに応じたコマンドを実行する (README の「ジェスチャ」を参照)。SIGUSR1 で一時停止と再開を切り替えられる。

    \b
    例:
      weyeland run --cursor                  注視した所にカーソルを動かす
      weyeland run --cursor continuous       視線にカーソルを追従させ続ける
      weyeland run --focus                   注視したウィンドウにフォーカスする
      weyeland run --record gaze.jsonl       視線を記録する (heatmap の入力)
      weyeland run --print | jq .            視線座標を stdout に流す
      weyeland run --config youtube          ~/.config/weyeland/youtube.toml を使う
    """
    from weyeland import run as run_
    from weyeland.config import CameraConfig
    from weyeland.gaze import FilterParams

    config = _load_config(
        paths.named_config_path(config_name) if config_name is not None else None
    )
    # 視線モデルは calibrate と同じカメラの設定で使いたいので、--config のファイルに
    # [camera] がなければ、ほかのコマンドと同じく既定の設定ファイルのものを使う
    camera_config = config
    if config_name is not None and (config is None or config.camera == CameraConfig()):
        camera_config = _load_config(None)
    if focus is None:
        focus = bool(config and config.focus.enabled)
    if focus_dwell is None:
        dwell = config.focus.dwell if config else None
        focus_dwell = 0.5 if dwell is None else dwell

    model = _load_model(_model_path(ctx), required=True)
    assert model is not None
    needs_hypr = any(b.action for b in config.binds) if config else False
    hypr = _hyprland(required=bool(cursor or focus or needs_hypr))
    opts = run_.Options(
        cursor=cursor,
        focus=focus,
        focus_dwell=focus_dwell,
        fixation_radius=fixation_radius,
        print_=print_,
        record=record,
        filter=FilterParams(min_cutoff=min_cutoff, beta=beta),
        config=config,
        eye_model=_load_eye_model(),
    )
    _with_camera(
        camera,
        lambda cam, tracker: run_.run(cam, tracker, model, hypr, opts),
        camera_config,
    )


@cli.command(short_help="Hyprland との連携を診断する")
def doctor() -> None:
    """Hyprland の操作 (ウィンドウ移動、フォーカス、全画面、カーソル) を試して報告する。

    ウィンドウがモニタに移らないなど、Hyprland との連携がおかしいときに使う。試したコマンドと結果を表示し、~/.cache/weyeland/doctor.log にも書き出す。
    """
    from weyeland import doctor as doctor_
    from weyeland.hyprland import Hyprland, HyprlandError

    try:
        code = doctor_.run(Hyprland())
    except HyprlandError as e:
        _fail(str(e))
    sys.exit(code)


@cli.command(short_help="視線の記録からヒートマップを作る")
@click.argument(
    "record",
    metavar="RECORD",
    type=click.Path(path_type=Path, dir_okay=False),
    callback=lambda ctx, param, value: _existing_record(value),
)
@click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path, dir_okay=False),
    default=Path("heatmap.png"),
    show_default=True,
    help="出力する画像のパス",
)
@click.option(
    "--scale", type=float, default=0.5, show_default=True, help="出力画像の縮尺"
)
@click.option(
    "--sigma",
    type=float,
    default=40.0,
    show_default=True,
    help="ぼかしの幅 [論理ピクセル]",
)
@click.option("--fixations-only", is_flag=True, help="注視中の点だけを使う")
@click.option(
    "--background",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    help="背景にする画像 (例: grim で撮った全画面のスクリーンショット)",
)
def heatmap(
    record: Path,
    output: Path,
    scale: float,
    sigma: float,
    fixations_only: bool,
    background: Path | None,
) -> None:
    """視線の記録 RECORD からヒートマップの画像を作る。

    RECORD は weyeland run --record FILE で書き出した JSON Lines ファイル。

    \b
    例:
      weyeland run --record gaze.jsonl      まず視線を記録する (Ctrl-C で終わる)
      weyeland heatmap gaze.jsonl           heatmap.png を作る
      grim screen.png && weyeland heatmap gaze.jsonl --background screen.png
    """
    from weyeland import heatmap as heatmap_

    sys.exit(heatmap_.run(record, output, scale, sigma, fixations_only, background))


def main() -> None:
    cli()


if __name__ == "__main__":
    main()
