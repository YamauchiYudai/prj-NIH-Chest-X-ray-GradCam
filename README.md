# NIH Chest X-ray Classification & Grad-CAM Analysis

## 概要 (Overview)
本プロジェクトは、NIH Chest X-ray データセットを用いて胸部X線画像の病変分類（マルチラベル分類）を行い、Grad-CAM (Gradient-weighted Class Activation Mapping) を用いてモデルの判断根拠を可視化するアプリケーションです。

Docker環境で完結し、Hydraを用いた柔軟な実験構成管理、TensorBoardによる学習モニタリング、および **Optunaによるハイパーパラメータ自動最適化** をサポートしています。

## 特徴 (Features)
*   **マルチモデル対応**: ResNet50, DenseNet121, EfficientNetなどを設定ファイルで切り替え可能。
*   **Grad-CAM 可視化**: 学習済みモデルが画像のどこに注目しているかをヒートマップで表示。
*   **実験管理 (Hydra)**: パラメータ（エポック数、学習率、モデル種別など）をコマンドラインから簡単に変更・管理。
*   **自動最適化 (Optuna)**: 最適な学習率やバッチサイズを自動探索。
*   **再現性**: Dockerコンテナにより、環境差異を排除した実行が可能。

## ディレクトリ構造

```
prj-VinDRCXR-GradCam/
├── conf/                   # Hydra設定ファイル (config.yaml, model/*.yaml, dataset/*.yaml)
├── data/                   # データセット格納場所 (NIH Chest X-ray images & CSV)
├── outputs/                # 学習結果の出力先 (ログ、モデル重み、Grad-CAM画像)
├── multirun/               # Optunaスイープ（複数試行）の結果出力先
├── src/                    # ソースコード
│   ├── data/               # データ読み込み・前処理
│   ├── models/             # モデル定義
│   ├── utils/              # 学習ループ、パス解決などのユーティリティ
│   └── visualization/      # Grad-CAM実装
├── Dockerfile              # Docker環境定義
├── docker-compose.yml      # コンテナ構成
├── main.py                 # 学習・評価・可視化のメインスクリプト
├── verify_pipeline.py      # 動作確認用スクリプト (Legacy)
└── requirements.txt        # Python依存ライブラリ
```

## 前提条件 (Prerequisites)
*   **Docker Desktop**: インストール済みであること。
*   **データセット**: NIH Chest X-ray Dataset を `data/` ディレクトリに配置済みであること。

## 使い方 (Usage)

### 1. 環境構築と起動
プロジェクトのルートディレクトリで以下のコマンドを実行し、Dockerコンテナをビルド・起動します。

```bash
docker compose build
docker compose up -d
```

### 2. テストの実行 (Testing)
本プロジェクトには、パイプラインの健全性を確認するための複数のテスト方法があります。

#### 2.1. 開発用統合テスト (Smoke Test) **【推奨】**
ダミーデータを自動生成し、学習・推論・可視化・Pickle化など、パイプライン全体がエラーなく動作するかを短時間で検証します。コード変更後は必ず実行してください。

```bash
docker compose run --rm app python -m src.test.test_main
```

#### 2.2. ハイパーパラメータ最適化の動作テスト
Optunaによる最適化機能が正しく動作するかを確認する場合、以下のコマンドで小規模なスイープを実行します。

```bash
docker compose run --rm app python main.py -m hydra.sweeper.n_trials=2 hydra.sweeper.n_jobs=1 epochs=1 dataset.batch_size=2 dataset.num_workers=0 dataset.data_dir=src/test/test_data
```

### 3. モデルの学習 (Training)
データセット全体を使って通常の学習（シングルラン）を実行します。

```bash
docker compose exec app python main.py
```

### 4. ハイパーパラメータ最適化 (Hyperparameter Optimization)
Optunaを使用して、最適なパラメータを自動探索します。`-m` (multirun) フラグを付けることで有効になります。

```bash
docker compose exec app python main.py -m
```
実行すると、`conf/config.yaml` で定義された探索空間（学習率など）に基づいて複数の試行が行われます。

#### 最適化パラメータの変更
探索空間や試行回数をコマンドラインから上書きできます。

```bash
# 試行回数を50回にし、モデルをDenseNetに変更して探索
docker compose exec app python main.py -m hydra.sweeper.n_trials=50 model=densenet121
```

### 5. 学習の高速化 (Optional)
画像を事前にPickle化してI/Oを高速化します。

```bash
# 1. 前処理
docker compose run --rm app python -m src.preprocessing.create_picklefiles

# 2. 高速学習実行
docker compose exec app python main.py dataset.use_pickle=true
```

### 6. モニタリング (TensorBoard)
学習中のLossやAccuracyを確認します。

```bash
docker compose exec app tensorboard --logdir outputs --host 0.0.0.0
```
ブラウザで [http://localhost:6006](http://localhost:6006) にアクセスしてください。Optunaによるスイープ結果（`multirun/` ディレクトリ）を確認したい場合は、`--logdir multirun` と指定するか、親ディレクトリを指定してください。

---

## 補足
*   **Legacy Smoke Test**: `docker compose exec app python verify_pipeline.py` は古い検証スクリプトですが、簡易確認には利用可能です。
*   **単一画像推論**: `predict.py` は開発中の機能です。