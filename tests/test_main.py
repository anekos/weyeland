from pathlib import Path

from click.testing import CliRunner

from weyeland.main import cli


def test_help_lists_commands() -> None:
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for name in ("preview", "calibrate", "check", "run", "heatmap", "doctor"):
        assert name in result.output


def test_run_requires_model(tmp_path: Path) -> None:
    missing = tmp_path / "model.json"
    result = CliRunner().invoke(cli, ["--model", str(missing), "run"])
    assert result.exit_code == 1
    assert "not found" in result.output


def test_cursor_without_value_means_fixation() -> None:
    cmd = cli.commands["run"]
    ctx = cmd.make_context("run", ["--cursor"])
    assert ctx.params["cursor"] == "fixation"
    ctx = cmd.make_context("run", ["--cursor", "continuous"])
    assert ctx.params["cursor"] == "continuous"
    ctx = cmd.make_context("run", [])
    assert ctx.params["cursor"] is None


def test_camera_options_are_shared() -> None:
    for name in ("preview", "calibrate", "check", "run"):
        cmd = cli.commands[name]
        ctx = cmd.make_context(name, ["--camera", "1", "--fps", "60"])
        camera = ctx.params
        assert camera["device"] == "1"
        assert camera["fps"] == 60


def test_config_name_or_path(monkeypatch, tmp_path: Path) -> None:
    from weyeland import paths

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    base = tmp_path / "weyeland"
    assert paths.named_config_path("youtube") == base / "youtube.toml"
    assert paths.named_config_path("youtube.toml") == base / "youtube.toml"
    assert paths.named_config_path("./my.toml") == Path("./my.toml")
    assert paths.named_config_path("/etc/w.toml") == Path("/etc/w.toml")


def test_camera_settings_precedence() -> None:
    from weyeland.config import CameraConfig, Config
    from weyeland.main import CameraArgs, _camera_settings

    none = CameraArgs(None, None, None, None)
    assert _camera_settings(none, None) == CameraArgs("/dev/video0", None, None, 30)
    config = Config(camera=CameraConfig("/dev/video2", 1920, 1080, 60))
    assert _camera_settings(none, config) == CameraArgs("/dev/video2", 1920, 1080, 60)
    cli_args = CameraArgs(None, 640, 480, None)
    assert _camera_settings(cli_args, config) == CameraArgs("/dev/video2", 640, 480, 60)


def test_width_needs_height() -> None:
    result = CliRunner().invoke(cli, ["preview", "--width", "1920"])
    assert result.exit_code == 1
    assert "--height" in result.output


def test_focus_flag_is_tristate() -> None:
    cmd = cli.commands["run"]
    assert cmd.make_context("run", []).params["focus"] is None
    assert cmd.make_context("run", ["--focus"]).params["focus"] is True
    assert cmd.make_context("run", ["--no-focus"]).params["focus"] is False
