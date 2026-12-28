# AtmosToy Studio (`weather-toy`)

**AtmosToy Studio** は、全球 `64×32` (5.625°) / `128×64` (2.8125°) / `240×121` (1.5°) の WeatherBench 2 ERA5 格子スケールで AI 気象モデル（Encoder–Processor–Decoder）を **GUI 上のノード操作で自由に組み替え、本物の ERA5 データ取得・PyTorch 実学習・WeatherBench 準拠の Forecast Verification まで完結できる教育向け OSS サンドボックス（MIT ライセンス）** です。

> **English Summary:** An MIT-licensed, browser-based educational sandbox for fetching real WeatherBench 2 ERA5 reanalysis & climatology data (`64×32`, `128×64`, `240×121`), editing Encoder–Processor–Decoder DAG architectures visually (`UNet`, `ViT`, spherical multi-mesh `GNN`, `AFNO`), training them dynamically in Pure PyTorch, and running full meteorological forecast verification.

---

## 4タブ構成の機能

1. **Data Studio（実 ERA5 / WeatherBench 2 取得・差分キャッシュ・プレビュー）**
   - 公開 GCS Zarr（`64×32` / `240×121`）および公式 1990–2019 気候値 Zarr を **API キー不要（匿名アクセス）** で直接スライス取得（`128×64` は `240×121` キャッシュからのローカル再格子化で追加 DL ゼロにも対応）
   - 変数×年ごとの共有差分キャッシュ、単位変換（Z500 → `m`, MSLP → `hPa` 等）・カスタム ERA5 要素追加・**Train 期間のみの標準化統計量算出**による時間リーク防止
   - 取得済みデータパックの本物の ERA5 天気図（等高度線・海岸線・実日時）プレビュー
2. **Model Editor（2階層ノードベース DAG エディタ）**
   - 4 つの組み込みテンプレート（**UNet型 / ViT型 / GNN型 / AFNO型**）とマクロ構造（`WeatherInput → Encoder → Processor(×N) → Decoder → ForecastHead`）＋ダブルクリックで展開するミクロ DAG（`LayerNorm`, `RMSNorm`, `MultiHeadSelfAttention`, `CircularConv2d`, `SpectralConv2d`, `GridToMesh`, `MeshGraphConv`, `MeshToGrid`, `MLP`, `Add`, `LayerScaleAdd`, `Concat`）
   - 全テンソルを **Channel-Last 規約（`Grid` / `Tokens` / `Mesh` の 3 型）** に統一し、Pure PyTorch の正二十面体マルチメッシュ GNN（PyG 不要）・リアルタイム形状推論・奇数緯度 (`240×121`) 自動パディング＆復元・ViT 推奨 `patch_size` ワンクリック適用・**PyTorch 実測 Dry-Run**・`Pre-LN ⇄ Post-LN` 切替・Pure PyTorch `.py` コード書き出しに対応
3. **Train & Forecast（動的 PyTorch コンパイル＋実学習）**
   - 編集した JSON IR をそのまま `nn.Module` へ動的コンパイル（`graph/compiler.py`）し、CUDA / MPS / CPU 上で実学習（AdamW + Cosine LR + 配合 Loss デザイナ／カスタム PyTorch Loss + 編集可能な Rollout カリキュラム）
   - 学習完了時にモデル重み (`model.pt`) とテスト期間のフル検証結果 (`verification.json`) を `--work-dir/runs/<run_id>/` に自動保存
4. **Verification（WeatherBench 2 準拠 Forecast Verification パネル）**
   - 複数 Run のオーバーレイ比較（設定 Diff ハイライト・フォルダ整理・改名・削除・学習画面へのレシピ復元）
   - **緯度重み付き RMSE**（vs 持続予報・実気候値）、**実気候値基準 ACC**、**Skill Horizon（ACC = 0.6 到達時間）**、**Bias（系統誤差）**、**Activity Ratio（ぼやけ指標）**、**中高緯度東西パワースペクトル**
   - **空間誤差分布マップ**（空間 RMSE / 空間 Mean Bias）と **地域別スキル表**（Global / 北半球中高緯度 / 熱帯 / 南半球中高緯度 / 東アジア・日本周辺）
   - **実テスト事例ロールアウト（Best / Median / Worst 自動タグ）** と、**学習済み PyTorch 重みを使った実バタフライ効果摂動ロールアウト**

---

## クイックスタート（Windows / macOS / Linux）

### かんたんセットアップ（おすすめ・NVIDIA GPU 自動判定）

`scripts/install.py` が `nvidia-smi` から NVIDIA GPU とドライバ CUDA バージョンを自動判定して **CUDA 版 PyTorch** を導入し、バックエンド＋フロントエンドを一括ビルドします（Windows の PowerShell でも `npm.cmd` を自動選択するため ExecutionPolicy に引っかかりません）。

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

※PyTorch / Zarr を入れずに UI だけ試す場合は `pip install -e .` のみでもデモモードで起動します。

---

## Google Colab で試す（無料 T4 GPU 対応）

Colab には **CUDA 版 PyTorch と Node.js がプリインストール済み** のため、追加アカウント（ngrok 等）不要・約 1〜2 分で GPU 付き GUI を起動できます。

### 方法 A: ノートブックをそのまま開く（おすすめ）

リポジトリ同梱の [`notebooks/AtmosToy_Studio_Colab.ipynb`](./notebooks/AtmosToy_Studio_Colab.ipynb) を Google Colab で開き、**「ランタイム」→「ランタイムのタイプを変更」→ `T4 GPU`** を選んで上から実行してください。

- Colab 直リンク:
  `https://colab.research.google.com/github/adsc3/weather_toy/blob/main/notebooks/AtmosToy_Studio_Colab.ipynb`

### 方法 B: 新規 Colab ノートブックにコピペして起動

1. Google Colab で新規ノートブックを作成し、**「ランタイム」→「ランタイムのタイプを変更」→ `T4 GPU`** に切り替えます。
2. **セル 1（取得＆セットアップ）** を実行します（Colab 既存の CUDA PyTorch をそのまま利用します）：

```python
import os, subprocess

REPO_DIR = "/content/weather_toy"
if not os.path.isdir(REPO_DIR):
    subprocess.check_call([
        "git", "clone", "--depth", "1",
        "https://github.com/adsc3/weather_toy.git", REPO_DIR,
    ])

# 既存 CUDA PyTorch を活かしてバックエンド依存のみ導入 + フロントエンドビルド
subprocess.check_call(["pip", "install", "-q", "--prefer-binary", "-e", f"{REPO_DIR}/backend[ml]"])
subprocess.check_call(["npm", "install", "--no-audit", "--no-fund"], cwd=f"{REPO_DIR}/frontend")
subprocess.check_call(["npm", "run", "build"], cwd=f"{REPO_DIR}/frontend")
```

3. **セル 2（サーバー起動＆GUI を別タブで開く）** を実行します：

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

# Colab 標準プロキシ経由で別タブ起動（ngrok 等不要）
output.serve_kernel_port_as_window(8000, anchor_text="🚀 AtmosToy Studio を別タブで開く")
```

#### Google Colab (T4 / RAM 12.7GB / VRAM 15GB) での利用ヒント
- **データ永続化**: セッション切断後も ERA5 キャッシュや学習済み Run を残したい場合は、セル 2 の前に `from google.colab import drive; drive.mount('/content/drive')` を実行し、`WORK_DIR = "/content/drive/MyDrive/atmostoy_workspace"` に指定してください。
- **解像度の目安**:
  - `64×32 (5.625°)`: 全モデルが数秒〜数十秒で学習でき、試行錯誤に最適。
  - `128×64 (2.8125°)`: T4 でも快適（ViT は推奨 `patch_size=4` をワンクリック適用）。
  - `240×121 (1.5°)`: T4 の場合、年数・変数数を絞って RAM 12.7GB 以内に収め、ViT は推奨 `patch_size=8` を適用してください。
- **別タブが開けない場合**: ブラウザのサードパーティ Cookie ブロック等で Colab プロキシが弾かれる場合は、セル内で `output.serve_kernel_port_as_iframe(8000, height=900)` を利用するか、Colab ドメインの Cookie を許可してください。

---

## セキュリティ上の注意

AtmosToy Studio は **信頼されたローカル環境または個人の Google Colab ランタイム向けの単一ユーザー教育ツール** として設計されています。

- 任意の PyTorch Loss 式を記述・実行できる **Custom PyTorch Loss 機能** を備えているため、認証なしでインターネットや共有ネットワークへ公開（`--host 0.0.0.0` での外部公開、公開トンネル URL の共有等）しないでください。
- 既定では `127.0.0.1` にバインドされ、CORS もローカル開発オリジンのみに制限されています。

---

## ライセンス

[MIT License](./LICENSE)
