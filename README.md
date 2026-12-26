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

### 2. キャリブレーション

```console
$ weyeland calibrate
```

全画面に赤い点が順に出るので、頭をなるべく動かさずに目で追う。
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

`--focus` で `focuswindow` を送ると、Hyprland の設定によってはカーソルがウィンドウの中央にワープする。
いやなら `cursor:no_warps = true` にする。

### 4. ヒートマップ

```console
$ grim screenshot.png                  # 背景にするスクリーンショット (任意)
$ weyeland heatmap gaze.jsonl -o heatmap.png --background screenshot.png
$ weyeland heatmap gaze.jsonl --fixations-only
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
