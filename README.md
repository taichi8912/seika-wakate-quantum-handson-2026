# 量子計算・量子機械学習 ハンズオン教材

> 講義「**量子計算・量子機械学習の基礎 〜生命情報解析への新アプローチ〜**」の後半ハンズオン用リポジトリです。
> Google Colab 上で、量子計算の基礎から量子機械学習、そして実研究 **QTFPred** までを**手を動かして**体験できます。

[![Open PART A In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taichi8912/seika-wakate-quantum-handson-2026/blob/main/PartA_quantum_computing_basics.ipynb) ← **PART A: 量子計算の基礎**

[![Open PART B In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/taichi8912/seika-wakate-quantum-handson-2026/blob/main/PartB_quantum_machine_learning.ipynb) ← **PART B: 量子機械学習**

![PennyLane](https://img.shields.io/badge/PennyLane-0.42.3-blue) ![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![License](https://img.shields.io/badge/License-MIT-green)

---

## セミナー情報

| 項目 | 内容 |
|------|------|
| イベント | 生化学若い研究者の会 九州支部 × 日本生化学会九州支部例会 |
| 日時 | **2026年6月28日 (土)** |
| 会場 | J:COM ホルトホール大分 |
| 講師 | 松原 太一 (Taichi Matsubara), 博士(理学) |
| 演題 | 量子計算・量子機械学習の基礎 〜生命情報解析への新アプローチ〜 |
| 対象 | 学部・修士の学生（量子計算は初見、線形代数の前提を提示して進めます） |

---

## このリポジトリの使い方

1. 上の **「Open in Colab」バッジ**をクリックします（PART A から順に）。
2. Google アカウントでログインし、Colab が開いたら**上のセルから順番に ▶ を押して実行**します。
3. **ライブラリのインストールを含め、上から一度実行するだけで全部動きます**（ランタイムの再起動は不要です）。
4. 各トピックは「**自然言語＋数式の解説（Markdown）→ 対応するコード → グラフ・出力で視覚的に確認**」の3点セットで構成しています。

> ローカル（自分のPC）で動かしたい場合は、後述の [ローカル実行](#ローカルで実行する場合) を参照してください。

---

## 内容

### PART A — 量子計算の基礎 [`PartA_quantum_computing_basics.ipynb`](PartA_quantum_computing_basics.ipynb)
量子ビット・ゲート・測定・もつれを、PennyLane で実際に動かします。

- 量子ビットと状態ベクトル、**ブロッホ球**による可視化
- 1量子ビットゲート ($X, H, R_Y, R_Z$) と**測定 (Born則)**
- **重ね合わせと干渉**、量子乱数生成器
- テンソル積・2量子ビット・**量子もつれ (Bell状態)**

### PART B — 量子機械学習 [`PartB_quantum_machine_learning.ipynb`](PartB_quantum_machine_learning.ipynb)
「学習する量子回路」を作り、最後に **QTFPred** の量子回路を実機構成で再現します。

- 量子回路学習 (QCL) の4ステップ、ニューラルネットとの対応
- データの **Angle encoding**、変分量子回路、期待値測定と勾配学習
- トイデータでの**二値分類**（学習曲線・決定境界）と **data re-uploading**
- **QTFPred の量子畳み込み回路**（4量子ビット, 36パラメータ）の忠実再現と、DNA 配列への適用デモ

---

## 環境・依存

量子計算には **[PennyLane](https://pennylane.ai/)**（Xanadu 社の量子計算・量子機械学習ライブラリ）を使います。

- Colab 上では、各ノートブック冒頭のセルが `pennylane==0.42.3` を自動でインストールします（NumPy・matplotlib・PyTorch は Colab に標準搭載）。
- 本ハンズオンで紹介する原著 **QTFPred** は `pennylane==0.32.0` で実装されていますが、ここで使う API
  (`AngleEmbedding`, `StronglyEntanglingLayers`, `qml.qnn.TorchLayer` など) は最新版でも同一に動作します。
  Colab で確実に動かすため、検証済みの安定版 `0.42.3` を使用しています。

### ローカルで実行する場合

```bash
python -m venv venv && source venv/bin/activate   # Python 3.10+ 推奨
pip install -r requirements.txt
jupyter notebook   # PartA_*.ipynb / PartB_*.ipynb を開いて上から実行
```

ノートブックは [`tools/build_notebooks.py`](tools/build_notebooks.py)（nbformat）から再生成できます。

---

## 開発者

**松原 太一 (Taichi Matsubara)** — 博士(理学)
株式会社BlueMeme 研究員 ／ 九州大学 生体防御医学研究所 長﨑研究室 共同研究者

- X (Twitter): [@TaichiMResearch](https://x.com/TaichiMResearch)
- LinkedIn: [taichi-matsubara](https://www.linkedin.com/in/taichi-matsubara-5057011a7)
- GitHub: [@taichi8912](https://github.com/taichi8912)
- ブログ (LeapLeaper): [著者ページ](https://www.leapleaper.jp/author-list/matsubarataichi)

### 所属・関連リンク

- 株式会社BlueMeme: <https://www.bluememe.jp/>
- 九州大学 生体防御医学研究所 (MIB): <https://www.bioreg.kyushu-u.ac.jp/>
- 長﨑研究室 (Nagasaki Lab): <https://nagasakilab.csml.org/>

---

## 関連リソース

### 原著 QTFPred
量子機械学習でゲノムの転写因子結合を**塩基解像度**で予測する研究（本ハンズオン PART B の題材）。

- 公開リポジトリ: <https://github.com/taichi8912/QTFPred>
- 論文: Matsubara, T., *et al.* "QTFPred: robust high-performance quantum machine learning modeling that predicts main and cooperative transcription factor bindings with base resolution." *Briefings in Bioinformatics*, 26(6):bbaf604, 2025. DOI: [10.1093/bib/bbaf604](https://doi.org/10.1093/bib/bbaf604)

### 解説ブログ（LeapLeaper）
- [転写因子結合解析のための量子機械学習フレームワーク QTFPred — 著者解説](https://www.leapleaper.jp/2025/12/18/quantum-ml-framework4transcription-factor-binding-analysis/)
- [量子コンピューターとAI: ニューラルネットワークやLLMとの関係](https://www.leapleaper.jp/2023/08/03/quantum-computiing-and-ai/)
- [量子テレポーテーションを回路図と計算式で確認してみよう](https://www.leapleaper.jp/2023/05/25/check-quantum-teleportation-with-circuit-diagram-and-formulas/)
- [AlphaQubit: 人工知能が加速する量子コンピューター実現への道](https://www.leapleaper.jp/2025/01/09/alphaqubit-ai-accelerates-the-road2quantum-computing/)

### さらに学ぶための教材
- [PennyLane Demos](https://pennylane.ai/qml/) — 量子機械学習のチュートリアル集
- Mitarai et al., "Quantum Circuit Learning", *Phys. Rev. A* 98, 032309 (2018) — QCL の原典

---

## ライセンス

[MIT License](LICENSE) © 2026 Taichi Matsubara

## 引用

本教材や QTFPred を参照する場合は、上記 DOI の論文を引用してください。
