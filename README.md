# AtmosToy Studio (`weather-toy`)

**AtmosToy Studio** は、WeatherBench 2 の ERA5 データ（`64×32` / `128×64` / `240×121`）を使い、ブラウザ上で AI 気象モデル（Encoder–Processor–Decoder）の設計・PyTorch 学習・予報検証までを行える OSS サンドボックスです。

> **English Summary:** A browser-based sandbox for experimenting with global AI weather models on WeatherBench 2 ERA5 data (`64×32`, `128×64`, `240×121`)—covering data fetching, visual DAG model editing (`UNet`, `ViT`, `GNN`, `AFNO`), PyTorch training, and forecast verification. (MIT License)

---

## 主な機能

1. **Data Studio（データ取得・前処理・プレビュー）**
   - 公開 GCS 上の WeatherBench 2 ERA5 Zarr（`64×32` / `128×64` / `240×121`）および 1990–2019 気候値 Zarr を API キー不要で取得
   - 変数×年ごとの差分キャッシュ、単位変換（Z500 → `m`, MSLP → `hPa` など）、カスタム変数の追加、Train 期間のみを用いた標準化
   - 取得済みデータの天気図プレビュー（等高度線・海岸線）
2. **Model Editor（ノードベース DAG エディタ）**
   - 4 つの組み込みテンプレート（`UNet型` / `ViT型` / `GNN型` / `AFNO型`）をベースに、マクロ構造とサブグラフ内部の DAG を 2 階層で編集
   - テンソルを Channel-Last の 3 型（`Grid` / `Tokens` / `Mesh`）に統一し、球面畳み込み・Attention・波数別スペクトル層・正二十面体メッシュ GNN（ローカル接平面 ENU FiLM）などのブロックを組み合わせ可能
   - リアルタイム形状推論、PyTorch Dry-Run、`Pre-LN ⇄ Post-LN` 切替、スタンドアロン PyTorch コード（`.py`）出力
3. **Train & Forecast（学習・推論）**
   - 編集したモデル IR を `nn.Module` に動的コンパイルし、CUDA / MPS / CPU 上で学習（AdamW、LR スケジューラ、複合 Loss / カスタム PyTorch Loss、Rollout カリキュラム）
   - 学習完了時にモデル重み（`model.pt`）とテスト期間の検証結果（`verification.json`）を `--work-dir/runs/<run_id>/` に保存
4. **Verification（予報検証）**
   - 複数 Run の比較（設定差分の表示、フォルダ整理・改名・削除、学習設定の復元）
   - WeatherBench 2 準拠の検証指標：緯度重み付き RMSE（持続予報・気候値比較）、ACC、Skill Horizon（ACC = 0.6 到達時間）、Bias、Activity Ratio、東西パワースペクトル
   - 空間誤差マップ（RMSE / Mean Bias）と地域別スキル表（Global / 北半球中高緯度 / 熱帯 / 南半球中高緯度 / 東アジア・日本周辺）
   - テスト事例のロールアウト比較（Best / Median / Worst、基準モデルとの差分マップ）および初期値摂動ロールアウト実験

---

## 組み込みテンプレートと推奨デフォルト設定（ベンチマーク目安）

初期テンプレートは `64×32` ERA5 の **主要5変数（`Z500` / `T850` / `U500` / `V500` / `MSLP`）・2015–2020**（Train 2015–2018 / Val 2019 / Test 2020）および以下の共通学習設定を推奨デフォルトとしています。

- **学習設定**: `12 epochs`, `batch_size=32`（CUDA 既定）, `learning_rate=1e-3`, `Warmup 1ep + Cosine + StageLR`（`1step×6 (1.0×) → 2step×3 (0.5×) → 4step×3 (0.25×)`）, `Pure Lat-MSE`

RTX 3060（12 GB・`bf16` AMP）による 2020 年テストデータでの参考スコア（Z500 72h 持続予報 RMSE: `94.0 m`, 気候値 RMSE: `80.4 m`）：

| テンプレート | 主な構成 | パラメータ数 | 学習時間 | VRAM | Z500 RMSE (24h / 72h / 120h) | 72h ACC | Skill Horizon (ACC=0.6) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`UNet型`** | 球面パディング Conv + U-Net Skip | 769k | ~2.0 分 | 1.2 GB | `19.4 / 51.1 / 76.2 m` | `0.784` | **`106.3h` (4.4日)** |
| **`ViT型`** | 2×2 パッチ + 学習位置埋め込み・6層 | 1.30M | ~2.5 分 | 2.2 GB | `20.6 / 54.3 / 78.9 m` | `0.747` | **`95.8h` (4.0日)** |
| **`AFNO型`** | 正負緯度波数 2D FFT (`d=96`, 4層) | 600k | ~5.2 分 | 4.4 GB | `23.1 / 56.8 / 78.1 m` | `0.723` | **`93.9h` (3.9日)** |
| **`GNN型`** | 正二十面体 Ico L3 (642頂点・ENU FiLM, 6層) | 598k | ~4.7 分 | 4.9 GB | `27.0 / 62.1 / 82.9 m` | `0.669` | **`82.9h` (3.5日)** |

全 4 テンプレートが VRAM 5 GB 未満で動作し、主要 5 変数すべてで持続予報および気候値を大きく上回る精度（Z500 `Activity Ratio` `0.905–0.954`）を確認しています。

---

## クイックスタート（Windows / macOS / Linux）

### 自動セットアップ（推奨）

`scripts/install.py` が GPU 環境を判定して PyTorch を導入し、バックエンドとフロントエンドを一括でセットアップします。

```bash
git clone https://github.com/adsc3/weather_toy.git
cd weather_toy

python scripts/install.py
python -m weather_toy.cli launch --work-dir ./workspace
```

### 手動セットアップ

```bash
cd frontend && npm install && npm run build
cd ../backend && pip install --prefer-binary -e ".[ml]"
weather-toy launch --work-dir ./workspace
```

※ PyTorch / Zarr を入れずに UI のみ確認する場合は、`backend` で `pip install -e .` のみ実行してください。

---

## Google Colab で実行する

Colab 環境（T4 GPU など）では、プリインストール済みの CUDA 版 PyTorch と Node.js をそのまま利用して起動できます。

### 方法 A: 同梱ノートブックを開く

[`notebooks/AtmosToy_Studio_Colab.ipynb`](./notebooks/AtmosToy_Studio_Colab.ipynb) を Google Colab で開き、**「ランタイム」→「ランタイムのタイプを変更」→ `T4 GPU`** を選んで上から実行してください。

- Colab リンク:
  `https://colab.research.google.com/github/adsc3/weather_toy/blob/main/notebooks/AtmosToy_Studio_Colab.ipynb`

### 方法 B: 新規ノートブックから起動する

1. Google Colab で新規ノートブックを作成し、ランタイムのタイプを **`T4 GPU`** に変更します。
2. **セル 1（取得＆セットアップ）** を実行します：

```python
import os, subprocess

REPO_DIR = "/content/weather_toy"
if not os.path.isdir(REPO_DIR):
    subprocess.check_call([
        "git", "clone", "--depth", "1",
        "https://github.com/adsc3/weather_toy.git", REPO_DIR,
    ])

subprocess.check_call(["pip", "install", "-q", "--prefer-binary", "-e", f"{REPO_DIR}/backend[ml]"])
subprocess.check_call(["npm", "install", "--no-audit", "--no-fund"], cwd=f"{REPO_DIR}/frontend")
subprocess.check_call(["npm", "run", "build"], cwd=f"{REPO_DIR}/frontend")
```

3. **セル 2（サーバー起動＆GUI を開く）** を実行します：

```python
import os, subprocess, time, urllib.request
from google.colab import output

# Google Drive に保存したい場合は drive.mount('/content/drive') してパスを変更
WORK_DIR = "/content/atmostoy_workspace"
os.makedirs(WORK_DIR, exist_ok=True)

env = os.environ.copy()
env["WEATHER_TOY_WORK_DIR"] = WORK_DIR
subprocess.Popen(
    ["uvicorn", "weather_toy.server:app", "--host", "127.0.0.1", "--port", "8000"],
    cwd="/content/weather_toy/backend",
    env=env,
    stdout=open("/content/atmostoy_server.log", "w"),
    stderr=subprocess.STDOUT,
)

for _ in range(30):
    try:
        if urllib.request.urlopen("http://127.0.0.1:8000/api/health", timeout=2).status == 200:
            break
    except Exception:
        time.sleep(1)

output.serve_kernel_port_as_window(8000, anchor_text="AtmosToy Studio を別タブで開く")
```

#### Colab 利用時のメモ
- **データ永続化**: セッション切断後もキャッシュや Run を残したい場合は、セル 2 の前に `from google.colab import drive; drive.mount('/content/drive')` を実行し、`WORK_DIR = "/content/drive/MyDrive/atmostoy_workspace"` に変更してください。
- **解像度の目安（T4 / RAM 12.7GB / VRAM 15GB）**:
  - `64×32 (5.625°)`: 学習が速く、モデル構造の試行錯誤向け。
  - `128×64 (2.8125°)`: T4 で動作（ViT は `patch_size=4` 推奨）。
  - `240×121 (1.5°)`: RAM 12.7GB 以内に収まるよう年数・変数数を絞って利用（ViT は `patch_size=8` 推奨）。
- **別タブが開けない場合**: ブラウザのサードパーティ Cookie 制限等で弾かれる場合は、`output.serve_kernel_port_as_iframe(8000, height=900)` を使うか Colab ドメインの Cookie を許可してください。

---

## セキュリティ上の注意

AtmosToy Studio は、ローカル環境または個人の Google Colab ランタイムでの利用を想定しています。

- 任意の PyTorch Loss 式を実行できる **Custom PyTorch Loss 機能** を備えているため、認証なしでインターネットや共有ネットワークへ公開（`--host 0.0.0.0` での外部公開、公開トンネル URL の共有等）しないでください。
- 既定では `127.0.0.1` にバインドされ、CORS もローカル開発オリジンのみに制限されています。

---

## ライセンス

[MIT License](./LICENSE)
