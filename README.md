# weyeland

USB カメラの映像から視線を推定し、Hyprland の画面座標 (グローバルな論理座標) に変換する。
変換した座標は、カーソル操作、ウィンドウのフォーカス切替、JSON Lines での出力、記録とヒートマップに使える。

## 仕組み

1. OpenCV (V4L2) でカメラからフレームを読む
2. MediaPipe Face Landmarker で顔のランドマーク 478 点と、頭の姿勢 (変換行列) を取る
3. 目尻を基準にした虹彩の相対位置、まぶたの開き、頭の姿勢と位置を特徴量にする
4. キャリブレーションで集めたサンプルから、特徴量から画面座標への回帰 (二次の項つき ridge 回帰) を学習する
5. One Euro filter で平滑化し、分散ベースで注視 (fixation) を検出する
6. Hyprland の IPC ソケットに `movecursor` や `focuswindow` を送る

Web カメラでの視線推定の誤差は、よくて 2〜4° 程度。
60cm 離れた 24 インチのモニタなら 100〜200px くらいずれる。
ピクセル単位の操作には向かないが、どのウィンドウや領域を見ているかは十分わかる。

## インストール

```console
$ make setup
$ make install    # uv tool install で weyeland コマンドが入る
```

初回の実行時に、MediaPipe のモデル (約 3.7MB) を `~/.cache/weyeland/` にダウンロードする。

## 使い方

### 1. カメラの確認

```console
$ weyeland preview --camera /dev/video0
```

カメラ映像に目のランドマークと特徴量が重なって表示される。Esc で終了する。

取り込む解像度は、既定ではカメラが MJPG で 30 fps を出せるいちばん大きいものにする
(`--fps` を変えればそれに合わせる)。実際の値は起動時に `camera: /dev/video0 3840x2160 MJPG 30fps`
のように出る。重すぎるときは `--width 1920 --height 1080` のように指定するか、設定ファイルに書く。

```toml
# ~/.config/weyeland/config.toml
[camera]
device = "/dev/video0"
width = 1920
height = 1080
fps = 30
```

どのコマンドもこの `[camera]` を使う。コマンドラインで指定したものが優先する。
視線モデルは解像度を変えても動くが、ランドマークのぶれ方が変わるので、変えたら `calibrate` し直すとよい。

### 2. キャリブレーション

```console
$ weyeland calibrate
```

全画面に赤い点が順に出るので、ふだん画面を見るときと同じように、自然に見る。
頭を固定する必要はない。モデルは顔の向きと頭の位置も特徴量に使うので、
むしろ使うときと同じように顔を向けたほうが、別のモニタを見たときの精度が出る。
普段座っている範囲を外れるほど乗り出したり離れたりするのは避ける。
終わると交差検証での誤差が表示され、視線の位置に青い点が出るので、合っているかを確かめられる。

- 既定では、フォーカスしているモニタでキャリブレーションする
- モニタが複数あるときは `--all` で全モニタを順に回る (上から順)。
  `--monitor DP-2 --monitor DP-3` のように選んでもよい
- 実行するたびにサンプルが追記され、これまでの全サンプルからモデルを学習し直す
- やり直すときは `--reset` をつける
- 点を増やすと精度が上がる: `--grid 4` (16 点)
- 座り直したり、カメラを動かしたりしたらやり直す
- 頭の向きを少しずつ変えながら何回か実行すると、頭が動いても崩れにくくなる
- `--refit` で、保存済みのサンプルからモデルだけを学習し直せる

キャリブレーションをやり直さずに、最後の確認画面 (視線の位置に青い点が出る) だけを出すこともできる。

```console
$ weyeland check                  # フォーカスしているモニタで
$ weyeland check --monitor DP-3
```

データは `~/.local/share/weyeland/` (`samples.jsonl` と `model.json`) に保存される。

キャリブレーション画面は、普通のウィンドウとして開いてから、Hyprland の dispatcher
(`movetoworkspacesilent`、`focuswindow`、`fullscreen`) で目的のモニタに送って全画面にする。
終わると、もとのウィンドウにフォーカスを戻す。

複数のモニタをまたいで 1 つのモデルにするので、Hyprland のモニタの配置 (`x`、`y`) が、
机の上の実際の並びとだいたい合っているほうが精度が出る。

### 3. 実行

```console
$ weyeland run --print                 # 座標を JSON Lines で stdout に出す
$ weyeland run --cursor                # 注視した位置にカーソルを動かす
$ weyeland run --cursor continuous     # 視線に常に追従させる
$ weyeland run --focus                 # 0.5 秒見ていたウィンドウにフォーカスを移す
$ weyeland run --record gaze.jsonl     # 記録する (追記)
```

オプションは組み合わせられる。

出力の形式:

```json
{"type": "monitors", "monitors": [{"name": "DP-1", "x": 0, "y": 0, "w": 1920, "h": 1080}]}
{"type": "gaze", "t": 123.456, "time": 1798278439.84, "x": 812.3, "y": 401.9, "raw_x": 790.0, "raw_y": 420.1, "fixation": true, "fix_x": 805.2, "fix_y": 410.0, "fix_duration": 0.42}
```

`x`、`y` は平滑化したあとの値で、`raw_x`、`raw_y` は回帰の生の出力。

SIGUSR1 を送ると、カーソル操作とフォーカス切替を一時停止・再開する。キーに割り当てておくと便利。

```
bind = SUPER, G, exec, pkill -USR1 -f 'weyeland run'
```

調整用のオプション:

| オプション | 既定値 | 意味 |
|---|---|---|
| `--min-cutoff` | 0.4 | 平滑化の強さ。小さいほど滑らかになるが遅れる |
| `--beta` | 0.003 | 速い視線移動への追従の強さ |
| `--fixation-radius` | 80 | 注視とみなす広がり (論理ピクセル) |
| `--focus-dwell` | 0.5 | 同じウィンドウをこの秒数見ていたらフォーカスを移す。直近のこの秒数のうち 8 割の点がそのウィンドウに入っていればよい |

`--focus` と `--focus-dwell` は設定ファイルにも書ける。書いておけば `--focus` を付けなくてよい
(その回だけ止めるなら `--no-focus`)。

```toml
[focus]
enabled = true
dwell = 0.5
```

`--focus` で `focuswindow` を送ると、Hyprland の設定によってはカーソルがウィンドウの中央にワープする。
いやなら `cursor:no_warps = true` にする。

### 4. ヒートマップ

```console
$ grim screenshot.png                  # 背景にするスクリーンショット (任意)
$ weyeland heatmap gaze.jsonl -o heatmap.png --background screenshot.png
$ weyeland heatmap gaze.jsonl --fixations-only
```

## ジェスチャ (まばたき、ウインク)

`weyeland run` は、まばたきとウインクを検出する。
`~/.config/weyeland/config.toml` (または `--config`) に書いておくと、ジェスチャをしたときに、
**フォーカス中のウィンドウ** に応じた動作をする。

| ジェスチャ | やり方 |
|---|---|
| `long_blink` | 両目を 0.4 秒以上閉じる (普段のまばたきは 0.1〜0.15 秒) |
| `double_blink` | 短いまばたきを 0.5 秒以内に 2 回 |
| `wink_left` / `wink_right` | 左目 / 右目 (本人から見て) だけを 0.25 秒以上閉じる |

2 秒より長く閉じたのはジェスチャとみなさない。
`weyeland preview` で、目ごとに閉じたと判定されているか (`目  左 開  右 閉`) と、
検出したジェスチャが見られるので、まずそこで試すとよい。

### 目の開け閉めの学習 (calibrate-eyes)

何もしなければ、まぶたの開きを、目ごとに普段の開きと比べて判定する。
カメラが横にあって顔が斜めに写ると、遠い側の目は閉じてもあまり変化せず、
片目を閉じると反対の目まで細く写ったりして、ウインクを取りこぼす。
そういうときは、ふだんの位置と姿勢で次を実行する (2 分ほど)。

```console
$ weyeland calibrate-eyes
```

画面の指示に従って、両目を開ける、左目を閉じる、右目を閉じる、両目を閉じる、を 4 周する。
各段は、指示を読んで Space を押すと 2 秒後に記録が始まる。
始まりは低い音 1 つ (ポッ)、終わりは高い音 2 つ (ピピッ) で知らせる
(両目を閉じる段は、ピピッと鳴ったら目を開ける)。
両目を開ける段は、ピピッと鳴るまでの 8 秒間、全部のモニタを見回す (4 周で、上、下、左右と分けて見てもよい)。
カメラから離れたモニタを見上げたり見下ろしたりすると、まぶたの形と頭の向きが変わる。
その姿勢も「開いている」として覚えさせないと、そこを見ている間、片目を閉じていると誤判定する。
その間のまぶたのランドマーク、MediaPipe の blendshape (`eyeBlinkLeft` など)、顔の向きから、
どちらの目が閉じているかの分類器を学習し、`~/.local/share/weyeland/eyes.json` に保存する。
`run` と `preview` は、これがあれば自動で使う (preview では `(学習済みで判定)` と出る)。
preview では、判定が画面の上に大きく (閉じていれば赤で) 出て、変わるたびにターミナルにも出る。
`run` は、両目を閉じている間だけ視線の推定を止める (片目だけなら止めない)。
消せば、もとの判定に戻る。

区間ごとの交差検証で正解率が 8 割に届かない動作 (うまくできない側のウインクなど) は、
使わないことにする。そのジェスチャは出なくなるが、ふつうの目の開きを誤って
ウインクと判定することもなくなる。
できない動作の録画が他の動作と混ざって、その正解率まで下げることがあるので、
外す動作は 1 つずつ試して、残る動作がいちばん多くなるように選ぶ。

できないとわかっている動作は、`--skip` で飛ばせる (何度でも指定できる)。
録画しないので、その分早く終わる。

```console
$ weyeland calibrate-eyes --skip right
```

```toml
# 秒数は省略できる。既定値はこのとおり
[gestures]
long_blink = 0.4
double_blink = 0.5
wink = 0.25

# 上から順に見て、最初に合った bind だけを実行する
# class と title は、フォーカス中のウィンドウに search で合う正規表現 (省略すると何にでも合う)

[[bind]]
gesture = "long_blink"
class = "^firefox$"
title = "YouTube"
exec = "ydotool key 57:1 57:0"          # Space で再生 / 一時停止

[[bind]]
gesture = "wink_right"
class = "^firefox$"
exec = "ydotool key 29:1 15:1 15:0 29:0" # Ctrl+Tab

[[bind]]
gesture = "long_blink"
action = "focus"                          # それ以外では、見ているウィンドウにフォーカス
```

- `action`: `focus` (見ているウィンドウにフォーカスを移す) か `cursor` (見ている位置にカーソルを動かす)
- `exec`: `sh -c` で実行するコマンド。終わるのは待たない。次の環境変数が渡る

| 環境変数 | 中身 |
|---|---|
| `WEYELAND_GESTURE` | ジェスチャの名前 |
| `WEYELAND_X`, `WEYELAND_Y` | 目を閉じ始める直前の視線の位置 (論理ピクセル) |
| `WEYELAND_ACTIVE_ADDRESS`, `_CLASS`, `_TITLE` | フォーカス中のウィンドウ |
| `WEYELAND_GAZE_ADDRESS`, `_CLASS`, `_TITLE` | 見ていたウィンドウ |

`action` と `exec` は両方書いてもよい (`action` が先)。
class は `hyprctl clients` の `class` で確かめられる。
クリックやキー入力を送るには `ydotool` などを別に入れる (Hyprland の IPC からは送れない)。
`--print` や `--record` の出力には `{"type": "gesture", ...}` の行が入る。

設定ファイルを使い分けるときは、`--config` に名前かパスを渡す。
`/` を含まなければ名前とみなして `~/.config/weyeland/NAME.toml` を読み、含めばそのパスを読む
(今いるディレクトリのファイルは `./my.toml` と書く)。
そのファイルに `[camera]` がなければ、`config.toml` の `[camera]` を使う
(calibrate と同じ解像度で動かすため)。

```console
$ weyeland run --config youtube       # ~/.config/weyeland/youtube.toml
$ weyeland run --config ./my.toml
```

## 画面の文字

キャリブレーションなどの画面は日本語で出す。日本語のフォントは fontconfig (`fc-match`) で探す。
見つからなければ文字が豆腐になるので、`noto-fonts-cjk` などを入れるか、
`WEYELAND_FONT=/path/to/font.ttf` でフォントファイルを指定する。

## Hyprland のバージョンによる違い

Hyprland 0.55 以降で Lua の設定を使っていると、IPC の `dispatch` は Lua の `hl.dispatch(...)` として
評価されるので、`hl.dsp.*` の形で送る必要がある。しかも、効かない書き方でも `ok` が返ることがある。

そこで weyeland は、ウィンドウの移動やフォーカス、全画面、カーソル移動のたびに、書き方の候補を
順に送り、`j/clients` などで本当に効いたかを確かめる。効いた書き方は覚えておき、次からはそれを使う。

うまくいかないときは、まず次を実行する。テスト用のウィンドウで一通り試し、どの書き方が効いたかを表示する。
ログは `~/.cache/weyeland/doctor.log` にも残る。

```console
$ weyeland doctor
```

IPC のやりとりをすべて見たいときは `WEYELAND_DEBUG=1` をつける。
Lua と従来のどちらの書き方を先に試すかは自動で判定するが、環境変数で強制もできる。

```console
$ WEYELAND_HYPRLAND_DISPATCH=lua weyeland run --cursor
$ WEYELAND_HYPRLAND_DISPATCH=legacy weyeland run --cursor
```

## 開発

```console
$ make check    # mypy, ruff
$ make test     # check と pytest
```

`--camera` には動画ファイルも渡せる。録画した映像で、同じ条件のまま調整できる。
