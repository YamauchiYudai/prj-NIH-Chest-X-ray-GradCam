# Release v1.2.0 (2026-01-24)

本リリースでは、**Optuna によるハイパーパラメータ自動最適化 (HPO)** 機能が統合されました。これにより、手動でのパラメータ調整を行うことなく、学習率やバッチサイズの最適な組み合わせを効率的に探索できるようになりました。また、パイプラインの堅牢性向上とテスト環境の整備も行われています。

## 🚀 新機能 (New Features)

### 1. Optuna による自動最適化の統合
Hydra の `hydra-optuna-sweeper` プラグインを導入し、コマンドライン引数 `-m` (multirun) を付与するだけでハイパーパラメータ探索が可能になりました。

- **実装詳細**:
  - `conf/config.yaml` に `hydra.sweeper` 設定を追加。
  - **探索アルゴリズム**: TPE (Tree-structured Parzen Estimator)
  - **評価指標**: 検証セットの Binary Accuracy (最大化)
  - **デフォルト探索空間**:
    - `learning_rate`: 1e-5 〜 1e-2 (対数一様分布)
    - `dataset.batch_size`: [8, 16, 32] (カテゴリ選択)

### 2. コマンドラインからの柔軟な実験実行
従来の単一実行に加え、以下のような柔軟な実験が可能になりました。
```bash
# デフォルト設定での最適化実行
docker compose exec app python main.py -m

# 探索回数やモデルを変更して実行
docker compose exec app python main.py -m hydra.sweeper.n_trials=50 model=densenet121
```

## 🛠 変更・改善 (Changes & Improvements)

### パイプラインのロジック変更
- **戻り値の仕様変更**:
  Optuna が最適化指標を受け取れるよう、`main.py` の `main()` 関数および `src/utils/trainer.py` の `train_model()` 関数の戻り値を `None` から `float` (Best Validation Accuracy) に変更しました。

- **例外処理とペナルティスコア**:
  データセット読み込みエラーやモデルファイル欠損などの早期リターン (Early Return) 時に、`None` ではなく `0.0` を返すように修正しました。
  - **目的**: エラー発生時に Optuna の試行自体をクラッシュさせるのではなく、低いスコア（ペナルティ）として扱うことで、スイープ全体を中断させずに探索を継続させるため。

### 依存関係の更新
- `requirements.txt` に以下を追加:
  - `hydra-optuna-sweeper`
  - `optuna==2.10.1` (Hydra プラグインとの互換性確保のためバージョン固定)

## 🧪 テスト・品質保証 (Testing & QA)

- **開発用スモークテストの追加**:
  `src/test/test_main.py` を実装しました。ダミーデータを自動生成し、学習・推論・可視化・Pickle 化の全工程がエラーなく動作することを短時間で検証可能です。
  ```bash
  docker compose run --rm app python -m src.test.test_main
  ```

## 📚 ドキュメント (Documentation)

- **README.md の大幅更新**:
  - Optuna を用いた最適化の手順を追加。
  - テスト実行方法（Smoke Test, HPO Test）のセクションを追加。
  - ディレクトリ構造の説明に `multirun/` を追加。

## 📦 アップグレード手順 (How to Upgrade)

既存環境からアップデートする場合、新しい依存関係を含んだ Docker イメージの再ビルドが必要です。

```bash
git pull origin main
docker compose down
docker compose build --no-cache
docker compose up -d
```
