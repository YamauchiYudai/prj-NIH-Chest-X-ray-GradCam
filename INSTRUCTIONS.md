# プロジェクト詳細実行ガイド (Detailed Execution Guide)

このドキュメントは、**VinDRCXR-GradCam** プロジェクトの環境構築、開発フロー、学習、最適化、そして結果の可視化までの詳細な手順書です。

## 1. プロジェクト構成

```
prj-VinDRCXR-GradCam/
├── conf/                   # Hydra設定ファイル
│   ├── config.yaml         # 全体設定 (Optuna設定含む)
│   ├── model/              # モデル別設定 (resnet50, densenet121など)
│   └── dataset/            # データセット設定
├── data/                   # データセット格納場所 (NIH Chest X-ray images & CSV)
├── outputs/                # シングルランの学習結果出力先
├── multirun/               # Optuna最適化 (multirun) の結果出力先
├── src/                    # ソースコード
│   ├── data/               # データ読み込み
│   ├── models/             # モデル定義
│   ├── preprocessing/      # Pickle化などの前処理
│   ├── test/               # 統合テスト (Smoke Test)
│   ├── utils/              # 学習ループ等のユーティリティ
│   └── visualization/      # Grad-CAM実装
├── Dockerfile              # Docker環境定義
├── docker-compose.yml      # コンテナ構成
├── main.py                 # メインスクリプト
└── requirements.txt        # Python依存ライブラリ
```

## 2. データセットの準備 (Data Preparation)

本プロジェクトは **NIH Chest X-ray Dataset** を使用します。

1.  **ダウンロード**: [NIH Chest X-ray Dataset](https://nihcc.app.box.com/v/ChestXray-NIHCC) から `Data_Entry_2017.csv` と全画像 (`images_001.zip` 〜 `images_012.zip`) をダウンロードします。
2.  **配置**: プロジェクトルートに `data` ディレクトリを作成し、以下のように配置してください。すべての画像は解凍して `images` フォルダにまとめてください。

    ```
    prj-VinDRCXR-GradCam/
    └── data/
        ├── images/             # 全ての解凍された画像ファイル
        │   ├── 00000001_000.png
        │   └── ...
        └── Data_Entry_2017.csv # メタデータCSV
    ```
    ※ `conf/dataset/nih_chest_x_ray.yaml` の `data_dir` 設定はデフォルトで `"data"` を指しています。

## 3. Docker環境の構築 (Docker Setup)

プロジェクトのルートディレクトリで実行します。

```bash
# イメージのビルド (Optuna等の依存関係を含む)
docker compose build

# コンテナの起動 (バックグラウンド)
docker compose up -d
```

## 4. 開発プロセスとテスト (Development & Testing)

コードを変更した場合や、新しい環境で動作確認を行う場合は、必ず**スモークテスト（統合テスト）**を実行してください。

### スモークテストの実行
このテストは、ダミーデータを自動生成し、データ読み込み→学習→推論→Grad-CAM生成→Pickle化というパイプライン全体がエラーなく動作することを確認します。

```bash
docker compose run --rm app python -m src.test.test_main
```
*   所要時間: 数十秒程度
*   **重要**: このテストがパスしない状態でメインの学習を実行しないでください。

## 5. モデルの学習と実験 (Training & Experiments)

学習は `main.py` を通じて行います。Hydraを使用しているため、コマンドライン引数で柔軟に設定を変更可能です。

### A. 通常学習 (Single Run)
特定のモデル設定で1回だけ学習を行います。

```bash
# デフォルト設定 (ResNet50) で実行
docker compose exec app python main.py

# 設定を上書きして実行 (例: Epoch数変更、モデル変更)
docker compose exec app python main.py epochs=10 model=densenet121
```
*   結果出力先: `outputs/YYYY-MM-DD/HH-MM-SS/`

### B. ハイパーパラメータ最適化 (Optuna / HPO)
Optunaを使用して、学習率やバッチサイズなどの最適な組み合わせを自動探索します。`-m` (multirun) オプションを使用します。

```bash
# 定義された探索空間に従って最適化を実行
docker compose exec app python main.py -m
```
*   **探索空間の定義**: `conf/config.yaml` の `hydra.sweeper.params` に記述されています。
*   **早期リターン仕様**: データ読み込みエラーなどで試行が失敗した場合、スコア `0.0` (ペナルティ) が返され、最適化プロセス自体は止まらずに次の試行へ進みます。
*   結果出力先: `multirun/YYYY-MM-DD/HH-MM-SS/`

#### 探索設定のカスタマイズ
コマンドラインから探索条件を変更することも可能です。
```bash
# 試行回数を50回にし、モデルをDenseNetに変更、学習率の範囲を変更して探索
docker compose exec app python main.py -m hydra.sweeper.n_trials=50 model=densenet121 "learning_rate=tag(log, interval(1e-4, 1e-2))"
```

### C. 学習の高速化 (Pickle Mode)
画像の読み込みオーバーヘッドを減らすため、データを事前にリサイズしてPickle形式（バイナリ）で保存し、それを読み込んで学習します。

1.  **前処理 (Pickleファイルの作成)**:
    ```bash
docker compose run --rm app python -m src.preprocessing.create_picklefiles
```
    *   `data/pickles/` に `.pkl` ファイルが生成されます。

2.  **高速学習の実行**:
    ```bash
docker compose exec app python main.py dataset.use_pickle=true
```

## 6. 学習状況のモニタリング (Monitoring)

TensorBoardを使用して、LossやAccuracyの推移をリアルタイムで確認します。

```bash
# outputs (通常学習) と multirun (最適化) の両方を監視する場合
docker compose exec app tensorboard --logdir . --host 0.0.0.0
```
*   ブラウザで `http://localhost:6006` にアクセスします。
*   特定のログのみ見たい場合は `--logdir outputs` や `--logdir multirun` と指定してください。

## 7. 結果の確認とGrad-CAM (Result Analysis)

学習が完了すると、出力ディレクトリに以下のファイルが生成されます。

*   `best_model.pth`: 検証精度が最も高かった時点のモデルの重み。
*   `tensorboard_logs/`: TensorBoard用のログファイル。
*   **Grad-CAM 画像**:
    *   `gradcam_grid_{model}.png`: テストデータからランダムに選ばれた画像の可視化一覧。
    *   `gradcam_{Pathology}.png`: 各病変クラス（Cardiomegalyなど）について、陽性サンプルの判断根拠を可視化した画像。

## 8. 推論 (Inference)

学習済みモデルを使って、任意の画像に対して推論を行うことができます。

```bash
docker compose exec app python predict.py \
  outputs/YYYY-MM-DD/HH-MM-SS/best_model.pth \
  data/images/00000013_005.png \
  --config_path outputs/YYYY-MM-DD/HH-MM-SS/
```
*   引数1: 学習済みモデルのパス (`.pth`)
*   引数2: 推論したい画像のパス
*   `--config_path`: 学習時の設定ファイル (`.hydra` フォルダ等) があるディレクトリ。モデル構造を正しく復元するために必要です。