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

## Windows でのインストール・起動

### 事前準備

- [Git for Windows](https://git-scm.com/download/win)
- [Python 3.12](https://www.python.org/downloads/)（Python Launcher を含めてインストール）

PowerShell またはコマンドプロンプトで確認します。

```powershell
git --version
py -3.12 --version
```

### 初回インストール

任意の作業フォルダで以下を実行します。

```powershell
git clone https://github.com/radedance/TakaLab-Public.git
cd TakaLab-Public
.\setup.bat
```

セットアップが正常終了したら起動します。

```powershell
.\start.bat
```

「サンプル画像」または「開く」から始めてください。

### 次回以降の起動

```powershell
cd TakaLab-Public
.\start.bat
```

### 最新版への更新

TakaLabを終了し、クローン済みのフォルダで実行します。

```powershell
git pull --ff-only origin main
.\setup.bat
```

正常終了後に `.\start.bat` で起動してください。ローカルでソースを編集している場合は、更新前に変更を確認してください。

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
