# TakaLab — Photographic Structure Platform

配布版 v0.3.7.3.1 (Rating & Relighting)

写真の光・色彩・空間・視覚認知を可視化する実験的な写真研究・現像ツールです。

## はじめに

TakaLabは、写真を単に仕上げるだけでなく、写真の構造を観察し、撮影や現像の意図を検討するためのツールです。

### 主な機能

| Workspace | 用途 |
| --- | --- |
| Analysis / Lighting | 明度・階調・光の構造を観察 |
| Multi-scale / LOFE | 空間スケールごとの境界と Lost / Found Edges の候補を比較 |
| Color / Composition | 色相・彩度・構図・局所コントラストを可視化 |
| Space | AIによる相対深度・表面法線の推定 |
| Relighting | 推定法線を使った仮想照明 |
| Develop / Compare | RAW現像と現像前後の比較 |

マスクによる領域分析、写真のレーティング（0〜5、XでReject）、XMP評価の入出力、JPEG・16bit TIFF出力にも対応しています。

## ダウンロード・Windowsでの起動

**[v0.3.7.3.1 — Rating & Relighting（プレリリース）](https://github.com/radedance/TakaLab-Public/releases/tag/v0.3.7.3.1)**

1. リリースページの Assets から **Source code (zip)** をダウンロードし、すべて展開します。
2. [Python 3.12](https://www.python.org/downloads/) を Python Launcher とともにインストールします。
3. 展開したフォルダの `setup.bat` を実行し、正常終了を確認します。
4. `start.bat` を実行します。
5. 「サンプル画像」または「開く」から始めます。

Gitのインストールは不要です。ZIPにはPythonや依存ライブラリは同梱されていません。初回セットアップにはインターネット接続が必要です。

### Gitで取得する場合（任意）

```powershell
git clone --branch v0.3.7.3.1 --depth 1 https://github.com/radedance/TakaLab-Public.git
cd TakaLab-Public
.\setup.bat
.\start.bat
```

配布版はバージョン固定です。更新時は [Releases](https://github.com/radedance/TakaLab-Public/releases) から目的のバージョンを取得し、別フォルダに展開してください。

## クイックスタート

1. サンプル画像を開き、Analysisから各表示モードを試す。
2. Lighting・Color・LOFEで、同じ写真の異なる構造を比較する。
3. DevelopでExposure等を変更し、BeforeとOriginalを見比べる（Exposure 100 = +1 EV）。
4. SpaceでGeometry解析を実行する。RelightingにはMoGe-2の推定法線を使用する。
5. 必要に応じて設定をJSONで保存し、現像出力する。

## 手引書

配布版に対応した日本語の手引書（A5・表紙込み12ページ）を制作しています。印刷版はA4横・両面3枚の中綴じ仕様で、裏表紙のQRコードはこのリポジトリにリンクしています。

このREADMEも簡易操作ガイドとして利用できます。冊子PDFは現時点でリポジトリ未収録です。

## 注意事項

AI空間解析はモデルの初回取得にインターネット接続が必要です。推定結果は実測形状・視線計測ではありません。試験版のため、元画像のバックアップを推奨します。

ライセンスは未指定です。公開は再配布・改変の許諾を意味しません。
