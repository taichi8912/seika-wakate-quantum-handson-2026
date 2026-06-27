#!/usr/bin/env python3
"""Build the two hands-on Jupyter notebooks (PART A / PART B) with nbformat.

This generator keeps the notebooks reproducible: the markdown (with LaTeX) and
the validated PennyLane code live here as Python strings, and running this script
re-emits the .ipynb files next to the repo root.

    python tools/build_notebooks.py

Design principles (Request.7):
  * Every code cell is sandwiched as  intro(md) -> compute(code) -> discussion(md)
    so a first-time learner always knows what to expect and what the output means.
  * Concepts are introduced strictly top-to-bottom: nothing is used before it is
    explained (e.g. PennyLane's device/QNode comes *after* the qubit/state idea).
  * Circuits are drawn often (even single-qubit ones).
  * "Try it yourself" cells invite participants to change a variable and re-run.
"""
import os
import nbformat as nbf

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))


def md(source):
    return nbf.v4.new_markdown_cell(source.strip("\n"))


def code(source):
    return nbf.v4.new_code_cell(source.strip("\n"))


# Shared footer (links) reused at the bottom of both notebooks.
LINKS_FOOTER = r"""
### 開発者・関連リンク

- **開発者**: 松原 太一 (Taichi Matsubara), 博士(理学) — 株式会社BlueMeme 研究員 / 九州大学 生体防御医学研究所 長﨑研究室 共同研究者
- **X (Twitter)**: [@TaichiMResearch](https://x.com/TaichiMResearch)
- **LinkedIn**: [taichi-matsubara](https://www.linkedin.com/in/taichi-matsubara-5057011a7)
- **株式会社BlueMeme**: <https://www.bluememe.jp/>
- **九州大学 生体防御医学研究所 (MIB)**: <https://www.bioreg.kyushu-u.ac.jp/>
- **長﨑研究室 (Nagasaki Lab)**: <https://nagasakilab.csml.org/>
- **QTFPred (原著の公開リポジトリ)**: <https://github.com/taichi8912/QTFPred>
- **解説ブログ (LeapLeaper)**: <https://www.leapleaper.jp/author-list/matsubarataichi>
"""


# ============================================================
# PART A : Quantum computing basics
# ============================================================
def build_part_a():
    cells = []

    cells.append(md(r"""
# 量子計算の基礎ハンズオン (PART A)
## 〜 PennyLane で「重ね合わせ」と「もつれ」を動かす 〜

**生化学若い研究者の会 九州支部 × 日本生化学会九州支部例会**
2026年6月28日 @ J:COM ホルトホール大分 ／ 講師: 松原 太一 (博士(理学))

このノートブックは講義「量子計算・量子機械学習の基礎」の**後半ハンズオン PART A** です。
前半スライドで数式として見た内容を、Google Colab 上で実際に手を動かして確認します。

> **進め方**: 上のセルから順番に ▶ を押して実行してください。
> **ライブラリのインストールを含め、上から一度実行するだけで全部動きます**（ランタイムの再起動は不要です）。
> 各トピックは「**① 説明 → ② コード実行 → ③ 結果の読み解き**」の3点セットで進みます。

### このPARTで学ぶこと（この順番で積み上げます）
1. 古典ビットと量子ビット、**状態ベクトル**
2. PennyLane の道具（`device` と `QNode`）
3. **ブロッホ球** — 状態を球面上の点で見る
4. 1量子ビットゲート（$X, H, Y, Z$ と**パウリ回転** $R_X, R_Y, R_Z$）と回転の意味
5. **測定**（Born則）・量子乱数・重ね合わせと**干渉**
6. テンソル積・量子ビット数に対する**指数的な広がり** $2^n$
7. **量子もつれ** (Bell状態)

> **線形代数の前提**: 「縦ベクトル」「行列とベクトルの掛け算」「複素数の絶対値」が分かれば追えます。
> 必要な定義はその都度示します。
"""))

    # ---------- 0. setup ----------
    cells.append(md(r"""
## 0. 環境セットアップ

量子計算には **[PennyLane](https://pennylane.ai/)**（Xanadu 社が開発する量子計算・量子機械学習のオープンソースライブラリ）を使います。
まず PennyLane をインストールして読み込みます。**下の2セルを順に実行**してください（描画用の補助関数は §2 のあとで定義します）。
"""))

    cells.append(code(r"""
# PennyLane をインストール（numpy / matplotlib は Colab に標準搭載）
!pip install -q pennylane==0.42.3
"""))

    cells.append(code(r"""
import warnings
warnings.filterwarnings("ignore")  # keep the workshop output clean

%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
import pennylane as qml

print("PennyLane version:", qml.version())
print("NumPy version    :", np.__version__)
"""))

    HELPERS_CELL = code(r"""
# --- plotting helpers (run once; reused from section 3 onward) ---
# Now that we have seen device / QNode / qml.state in section 2, here are small
# drawing utilities (Bloch sphere + bar charts) used throughout the rest of the notebook.

def state_after(gates, n_wires=1):
    # Apply a list of 0-argument lambdas to a fresh simulator and return the state vector.
    dev = qml.device("default.qubit", wires=n_wires)
    @qml.qnode(dev)
    def circuit():
        for g in gates:
            g()
        return qml.state()
    return np.array(circuit())

def bloch_coords(state):
    # Bloch vector (<X>,<Y>,<Z>) of a 1-qubit pure state alpha|0> + beta|1>.
    a, b = complex(state[0]), complex(state[1])
    x = 2.0 * (a.conjugate() * b).real
    y = 2.0 * (a.conjugate() * b).imag
    z = abs(a) ** 2 - abs(b) ** 2
    return np.array([x, y, z])

def plot_bloch_states(states, labels, title="Bloch sphere"):
    fig = plt.figure(figsize=(5.2, 5.2))
    ax = fig.add_subplot(111, projection="3d")
    u, v = np.mgrid[0:2*np.pi:25j, 0:np.pi:13j]
    ax.plot_wireframe(np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v),
                      color="0.85", linewidth=0.4)
    ax.plot([-1, 1], [0, 0], [0, 0], color="0.6", lw=0.8)
    ax.plot([0, 0], [-1, 1], [0, 0], color="0.6", lw=0.8)
    ax.plot([0, 0], [0, 0], [-1, 1], color="0.6", lw=0.8)
    ax.text(0, 0, 1.3, "|0>", fontsize=9, color="0.4")
    ax.text(0, 0, -1.45, "|1>", fontsize=9, color="0.4")
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, (s, lab) in enumerate(zip(states, labels)):
        bv = bloch_coords(s)
        ax.quiver(0, 0, 0, bv[0], bv[1], bv[2],
                  color=colors[i % 10], lw=2.5, arrow_length_ratio=0.12)
        ax.text(1.15*bv[0], 1.15*bv[1], 1.15*bv[2], lab, fontsize=10, color=colors[i % 10])
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
    ax.set_xlabel("<X>"); ax.set_ylabel("<Y>"); ax.set_zlabel("<Z>")
    ax.set_title(title); ax.set_box_aspect([1, 1, 1])
    plt.tight_layout(); plt.show()

def plot_probs(probs, labels, title, xlabel="Measurement outcome"):
    probs = np.asarray(probs, dtype=float)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.bar([str(l) for l in labels], probs, color="#4472C4")
    ax.set_ylim(0, 1.05); ax.set_ylabel("Probability"); ax.set_xlabel(xlabel)
    ax.set_title(title)
    for i, p in enumerate(probs):
        ax.text(i, p + 0.02, f"{p:.2f}", ha="center", fontsize=9)
    plt.tight_layout(); plt.show()

print("helpers ready")
""")

    # ---------- 1. qubit & state vector ----------
    cells.append(md(r"""
## 1. 古典ビットと量子ビット — 状態ベクトル

**古典ビット**は 0 か 1 の**どちらか一方**でした。**量子ビット (qubit)** は、その2つの「重ね合わせ」を取れます。

$$|\psi\rangle = \alpha\,|0\rangle + \beta\,|1\rangle,\qquad \alpha,\beta\in\mathbb{C},\qquad |\alpha|^2+|\beta|^2=1$$

ここで基底 $|0\rangle, |1\rangle$ は**縦ベクトル**で表します（量子状態を縦ベクトルで書くのが約束です）。

$$|0\rangle=\begin{pmatrix}1\\0\end{pmatrix},\qquad |1\rangle=\begin{pmatrix}0\\1\end{pmatrix}$$

$\alpha,\beta$ を**確率振幅**と呼び、あとで「測定」すると確率 $|\alpha|^2$ で 0、$|\beta|^2$ で 1 が出ます（§5）。
条件 $|\alpha|^2+|\beta|^2=1$ は「確率の合計が1」を意味します（**規格化**）。

代表的な重ね合わせ状態を、定義どおり numpy の縦ベクトルとして作ってみましょう。

$$|+\rangle=\tfrac{1}{\sqrt2}\big(|0\rangle+|1\rangle\big),\qquad
  |-\rangle=\tfrac{1}{\sqrt2}\big(|0\rangle-|1\rangle\big)$$
"""))

    cells.append(code(r"""
# Build the basic states *by hand* as column vectors (no quantum library yet -- just numpy)
ket0 = np.array([1, 0], dtype=complex)            # |0>
ket1 = np.array([0, 1], dtype=complex)            # |1>
ket_plus  = (ket0 + ket1) / np.sqrt(2)            # |+>
ket_minus = (ket0 - ket1) / np.sqrt(2)            # |->

for name, s in [("|0>", ket0), ("|1>", ket1), ("|+>", ket_plus), ("|->", ket_minus)]:
    probs = np.abs(s) ** 2                          # Born rule: probability = |amplitude|^2
    print(f"{name}: vector = {np.round(s,3)},  P(0)={probs[0]:.2f}, P(1)={probs[1]:.2f},  norm={np.sum(probs):.2f}")
"""))

    cells.append(md(r"""
**結果の読み解き**:
- $|0\rangle, |1\rangle$ は古典ビットに対応し、測定すれば必ず 0 / 1 が出ます（確率が 1.00）。
- $|+\rangle, |-\rangle$ は **0 と 1 が 50:50** の重ね合わせです。**振幅の符号**だけが違う（$+$ と $-$）点に注目してください。確率（振幅の絶対値の2乗）は同じ 0.5/0.5 ですが、この符号の違い（=**位相**）が後で**干渉**として効いてきます（§7）。
- どの状態も `norm`（確率の合計）が **1.00** です。これが規格化条件です。
"""))

    # ---------- 2. PennyLane device/QNode ----------
    cells.append(md(r"""
## 2. PennyLane の道具 — `device` と `QNode`

状態ベクトルが分かったので、それを**計算機で操作する道具**を導入します。PennyLane は次の2つで動きます。

- **device**: 計算を実行する「量子コンピュータ／シミュレータ」。ここでは状態ベクトルを厳密に計算するシミュレータ `default.qubit` を使います。
- **QNode**: 量子回路（ゲート列＋測定）を、`@qml.qnode(dev)` を付けた**ただの Python 関数**にしたもの。関数を呼ぶと回路が実行され、結果が返ります。

最初の回路は「**何もしない**（$|0\rangle$ のまま）」と「**$X$ をかける**」の2つです。
$X$ は古典の **NOT**（ビット反転 $|0\rangle\leftrightarrow|1\rangle$）に対応する、いちばん直感的なゲートです。
（ゲートの詳しい定義・行列表現は §4 で扱います。ここでは「$X$＝ビット反転」とだけ知っていれば十分です。）
"""))

    cells.append(code(r"""
# A device = a (simulated) quantum computer with 1 qubit
dev = qml.device("default.qubit", wires=1)

# A QNode = a quantum circuit written as a Python function
@qml.qnode(dev)
def do_nothing():
    return qml.state()          # prepare |0> and just read the state vector

@qml.qnode(dev)
def apply_not():
    qml.PauliX(0)               # X = NOT : flips |0> -> |1>
    return qml.state()

print("state of |0>      :", np.round(do_nothing(), 3))
print("state of X|0>=|1> :", np.round(apply_not(), 3))

# Even a 1-gate circuit is worth drawing -- let's visualize it
fig, ax = qml.draw_mpl(apply_not)()
ax.set_title("A minimal 1-qubit circuit: X (NOT) on |0>")
plt.show()
"""))

    cells.append(md(r"""
**結果の読み解き**: `do_nothing()` は $|0\rangle=(1,0)$ をそのまま返し、`apply_not()` は $X|0\rangle=|1\rangle=(0,1)$ を返しました。
**回路を Python 関数として書き、呼ぶだけで量子状態が得られる**——これが PennyLane の使い方の全てです。
以降はこの `device + QNode` のパターンを繰り返し使います。
"""))

    cells.append(HELPERS_CELL)

    # ---------- 3. Bloch sphere ----------
    cells.append(md(r"""
## 3. ブロッホ球 — 1量子ビットの状態を「球面上の点」で見る

1量子ビットの純粋状態は、2つの角度 $\theta,\varphi$ で書けて、半径1の球面（**ブロッホ球**）上の1点に対応します。

$$|\psi\rangle=\cos\frac{\theta}{2}\,|0\rangle+e^{i\varphi}\sin\frac{\theta}{2}\,|1\rangle$$

- 北極 $(\theta=0)$ … $|0\rangle$
- 南極 $(\theta=\pi)$ … $|1\rangle$
- 赤道 $(\theta=\pi/2)$ … $|+\rangle, |-\rangle, |+i\rangle, \dots$（測定すると 0/1 が 50:50）

§1 で作った状態ベクトルを、そのまま球面上にプロットしてみましょう（まだゲートは使いません）。
"""))

    cells.append(code(r"""
# Reuse the hand-built state vectors and put them on the Bloch sphere
ket_plus_i = (ket0 + 1j * ket1) / np.sqrt(2)     # |+i> = (|0> + i|1>)/sqrt(2)

states = [ket0, ket1, ket_plus, ket_minus, ket_plus_i]
labels = ["|0>", "|1>", "|+>", "|->", "|+i>"]
plot_bloch_states(states, labels, title="Five representative single-qubit states")
"""))

    cells.append(md(r"""
**結果の読み解き**: $|0\rangle$ は北極、$|1\rangle$ は南極に来ました。$|+\rangle, |-\rangle, |+i\rangle$ はすべて**赤道上**にあり、向き（経度 $\varphi$）だけが違います。
§1 で見た「$|+\rangle$ と $|-\rangle$ は確率は同じで位相だけ違う」が、ここでは「**赤道上で正反対を向くベクトル**」として一目で分かります。
次の §4 では、この球面上の点を**回す操作＝ゲート**を導入します。
"""))

    # ---------- 4. single-qubit gates ----------
    cells.append(md(r"""
## 4. 1量子ビットゲート — 状態を回す行列

ゲートは状態ベクトルに掛ける**ユニタリ行列**（長さを保つ＝球面上を動かす変換）です。

### パウリゲート（$180^\circ$ 回転）

$$X=\begin{pmatrix}0&1\\1&0\end{pmatrix},\qquad
  Y=\begin{pmatrix}0&-i\\ i&0\end{pmatrix},\qquad
  Z=\begin{pmatrix}1&0\\0&-1\end{pmatrix}$$

- $X$ は **NOT**（$|0\rangle\leftrightarrow|1\rangle$）。ブロッホ球では **X軸まわりに $180^\circ$** 回転。
- $Y$ は **Y軸まわりに $180^\circ$** 回転。
- $Z$ は **Z軸まわりに $180^\circ$** 回転で、$|0\rangle$ と $|1\rangle$ の**相対位相に $-1$ を掛けます**（例: $Z|+\rangle=\tfrac{1}{\sqrt2}(|0\rangle-|1\rangle)=|-\rangle$）。

### アダマールゲート（重ね合わせを作る）

$$H=\frac{1}{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix},\qquad H|0\rangle=|+\rangle,\quad H|1\rangle=|-\rangle$$

### パウリ回転ゲート（連続パラメータ＝あとで「学習するゲート」になる）

各パウリ $P\in\{X,Y,Z\}$ に対し $R_P(\theta)=e^{-i\theta P/2}$ と定義され、**ブロッホ球を $P$ 軸まわりに角度 $\theta$ 回す**操作です。

$$R_X(\theta)=\begin{pmatrix}\cos\frac{\theta}{2}&-i\sin\frac{\theta}{2}\\[4pt]-i\sin\frac{\theta}{2}&\cos\frac{\theta}{2}\end{pmatrix},\quad
R_Y(\theta)=\begin{pmatrix}\cos\frac{\theta}{2}&-\sin\frac{\theta}{2}\\[4pt]\sin\frac{\theta}{2}&\cos\frac{\theta}{2}\end{pmatrix},\quad
R_Z(\phi)=\begin{pmatrix}e^{-i\phi/2}&0\\[2pt]0&e^{i\phi/2}\end{pmatrix}$$

まず、**数式どおりの行列になっているか**をコードで確認します。
"""))

    cells.append(code(r"""
# Verify the gate matrices numerically (qml.matrix returns the unitary of an operation)
np.set_printoptions(precision=3, suppress=True)
print("X =\n", qml.matrix(qml.PauliX(0)));     print()
print("Y =\n", qml.matrix(qml.PauliY(0)));     print()
print("Z =\n", qml.matrix(qml.PauliZ(0)));     print()
print("H =\n", qml.matrix(qml.Hadamard(0)));   print()
print("RY(pi/2) =\n", qml.matrix(qml.RY(np.pi/2, wires=0)));  print()
print("RZ(pi/2) =\n", qml.matrix(qml.RZ(np.pi/2, wires=0)))
"""))

    cells.append(md(r"""
**行列の読み解き**: 印字された数値は、上の定義と**完全に一致**します。
- $X=\begin{pmatrix}0&1\\1&0\end{pmatrix}$（0と1を入れ替え）、$Z=\begin{pmatrix}1&0\\0&-1\end{pmatrix}$（下成分の符号だけ反転）。
- $H=\tfrac{1}{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$（重ね合わせを作る）。
- $R_Y(\pi/2),R_Z(\pi/2)$ は $\cos\tfrac{\theta}{2},\sin\tfrac{\theta}{2}$（や $e^{\pm i\phi/2}$）で書ける**回転行列**になっています。

これらの行列が状態ベクトルに掛かって、次に見るようにブロッホ球上の点を動かします。
"""))

    cells.append(md(r"""
**回転軸の確認**: ゲートが本当に「その軸まわりの回転」かを、ブロッホ球で見てみます。
$R_X(\theta)$ を $|0\rangle$ に少しずつ強くかけると、ベクトルは **X軸を中心**に北極から回っていくはずです。
"""))

    cells.append(code(r"""
# R_X(theta) on |0> : rotate around the X axis, sweeping theta from 0 to pi
angles = np.linspace(0, np.pi, 5)
sweep_x = [state_after([lambda th=th: qml.RX(th, wires=0)]) for th in angles]
labels_x = [f"RX({t:.2f})" for t in angles]
plot_bloch_states(sweep_x, labels_x, title="R_X(theta) rotates |0> around the X axis")

# Action of representative gates on |0>, with the resulting state vector
gate_defs = {
    "X|0>":        [lambda: qml.PauliX(0)],
    "H|0>":        [lambda: qml.Hadamard(0)],
    "Y|0>":        [lambda: qml.PauliY(0)],
    "RY(pi/3)|0>": [lambda: qml.RY(np.pi/3, wires=0)],
}
states, labels = [], []
for name, gates in gate_defs.items():
    s = state_after(gates)
    states.append(s); labels.append(name)
    print(f"{name:14s}: {np.round(s, 3)}")
plot_bloch_states(states, labels, title="Action of single-qubit gates on |0>")
"""))

    cells.append(code(r"""
# R_Y(theta) on |0> : rotation around the Y axis (sweeps along a meridian, |0> -> |1>)
angles = np.linspace(0, np.pi, 5)
sweep_y = [state_after([lambda th=th: qml.RY(th, wires=0)]) for th in angles]
plot_bloch_states(sweep_y, [f"RY({t:.2f})" for t in angles],
                  title="R_Y(theta) rotates |0> around the Y axis")

# R_Z(phi) on |0> would only add a global phase (|0> sits ON the Z axis, so it does not move).
# To *see* a Z-rotation we start from |+> on the equator; R_Z(phi) then spins it in the equatorial plane.
phis = np.linspace(0, np.pi, 5)
sweep_z = [state_after([lambda: qml.Hadamard(0), lambda ph=ph: qml.RZ(ph, wires=0)]) for ph in phis]
plot_bloch_states(sweep_z, [f"RZ({p:.2f})|+>" for p in phis],
                  title="R_Z(phi) rotates |+> around the Z axis (equatorial plane)")
"""))

    cells.append(md(r"""
**結果の読み解き**:
- $R_X(\theta)$ は $\theta$ を増やすほど $|0\rangle$（北極）を **X軸まわり**に回し、$\theta=\pi$ で南極側（$=X|0\rangle=|1\rangle$ 相当）へ到達します。
- $R_Y(\theta)$ は **Y軸まわり**（子午線に沿って $|0\rangle\to|1\rangle$）の回転です。
- $R_Z(\phi)$ は **Z軸まわり**の回転です。$|0\rangle$ は Z軸上にあり $R_Z$ では見た目が動かない（位相だけ）ので、ここでは赤道上の $|+\rangle$ にかけて回転を可視化しています。
- $H|0\rangle$ は赤道（$|+\rangle$）に来ます。「重ね合わせを作る」とは**赤道へ移す**ことだと分かります。
- $R_X, R_Y, R_Z$ は連続パラメータ（角度）を持つので、後半の量子機械学習では**この回転角が「学習するパラメータ」**になります。
"""))

    # ---------- 4b. quiz (participatory) ----------
    cells.append(md(r"""
## 4.5 体験コーナー（クイズ）— パウリゲート後の測定分布を予想しよう

ここで参加型のクイズです。**測定は Z基底**（0 か 1 を読む）で行います。パウリゲートの定義は再掲します。

$$X=\begin{pmatrix}0&1\\1&0\end{pmatrix}\ (\text{0と1を入れ替え}),\qquad
  Y=\begin{pmatrix}0&-i\\ i&0\end{pmatrix},\qquad
  Z=\begin{pmatrix}1&0\\0&-1\end{pmatrix}\ (\text{符号だけ反転})$$

**まず例を1つ**: $|0\rangle$ に $X$ をかけてから測ると？ → $X|0\rangle=|1\rangle$ なので **必ず 1**。下で確認します。
"""))

    cells.append(code(r"""
# Worked example: X on |0>, then measure in the Z basis (many shots)
shots = 2000
dev_s = qml.device("default.qubit", wires=1, shots=shots)
@qml.qnode(dev_s)
def example_X_on_0():
    qml.PauliX(0)
    return qml.sample(wires=0)

samples = example_X_on_0()
counts = np.bincount(samples, minlength=2) / shots
fig, ax = qml.draw_mpl(example_X_on_0)(); ax.set_title("Example: X on |0>, measured in Z basis"); plt.show()
plot_probs(counts, ["0", "1"], title=f"Example result: X|0> measured ({shots} shots)")
"""))

    cells.append(md(r"""
**クイズ（予想してから次のセルを実行）**: 次の3つの測定分布（Z基底）はどうなる？

1. $|0\rangle$ に **$Z$** をかけて測定 → ?
2. $|0\rangle$ に **$Y$** をかけて測定 → ?
3. $|+\rangle$（$=H|0\rangle$）に **$X$** をかけて測定 → ?

下のセルは `prep`（初期状態）と `gate`（かけるパウリ）を**自由に書き換えて何度でも試せます**。まず上の3問を予想し、`prep`/`gate` を変えて答え合わせをしましょう。
"""))

    cells.append(code(r"""
# === TRY IT YOURSELF ===  predict first, then run!  (edit the two values below)
prep = "0"     # allowed: "0" (start from |0>)  or  "+" (start from |+> = H|0>)
gate = "Z"     # allowed: "X", "Y", or "Z"
# ----------------------------------------------------
assert prep in ("0", "+"), "prep must be '0' or '+'"
assert gate in ("X", "Y", "Z"), "gate must be 'X', 'Y', or 'Z'"
shots = 2000
dev_q = qml.device("default.qubit", wires=1, shots=shots)
@qml.qnode(dev_q)
def quiz_circuit():
    if prep == "+":
        qml.Hadamard(0)
    {"X": lambda: qml.PauliX(0), "Y": lambda: qml.PauliY(0), "Z": lambda: qml.PauliZ(0)}[gate]()
    return qml.sample(wires=0)

samples = quiz_circuit()
counts = np.bincount(samples, minlength=2) / shots
fig, ax = qml.draw_mpl(quiz_circuit)(); ax.set_title(f"prep=|{prep}>, gate={gate}"); plt.show()
plot_probs(counts, ["0", "1"], title=f"Your experiment: {gate} on |{prep}>  ({shots} shots)")
"""))

    cells.append(md(r"""
**答え合わせ & 読み解き**（各問「計算結果 → ゲート定義からの理由 → Z基底での意味」）:

1. **$Z|0\rangle=|0\rangle$ → 必ず 0**。
   $Z=\mathrm{diag}(1,-1)$ は $|0\rangle$ に $1$ を掛けるだけで状態は不変。よって測定は確率 1 で 0。
2. **$Y|0\rangle=i|1\rangle$ → 必ず 1**。
   $Y=\begin{pmatrix}0&-i\\ i&0\end{pmatrix}$ は $|0\rangle$ を $i|1\rangle$ に移す。先頭の $i$ は**大域位相**で測定確率 $|振幅|^2$ には現れないため、$X|0\rangle$ と同じく確率 1 で 1。
3. **$X|+\rangle=|+\rangle$ → 50:50**。
   $|+\rangle$ は $X$ の不変状態（固有値 $+1$）なので状態は変わらず、Z基底では 0/1 が半々。
   - 補足: もし $Z|+\rangle$ を測ると、$Z|+\rangle=\tfrac{1}{\sqrt2}(|0\rangle-|1\rangle)=|-\rangle$ となり**振幅の符号がフリップ**します。しかし測定確率は $|振幅|^2$ にしか依存しないため、Z基底では依然 50:50。**位相の変化は Z基底では検出できません**——これが §7 で $H$ をかけて「干渉」として位相を引き出す理由です。

ポイント: **Z基底の測定確率を変えるのは「0↔1 を動かすゲート」だけ**。位相だけを変えるゲート（$Z$ など）は、Z基底の分布には現れません。これが次の §7「干渉」への伏線です。
"""))

    # ---------- 5. measurement & Born ----------
    cells.append(md(r"""
## 5. 測定と Born 則

量子状態は直接は読めません。**測定**すると、状態は基底のどれかに「確率的に」収縮します。

$$|\psi\rangle=\alpha|0\rangle+\beta|1\rangle \ \xrightarrow{\ \text{測定}\ }\
\begin{cases}0 & \text{確率 } |\alpha|^2\\[2pt] 1 & \text{確率 } |\beta|^2\end{cases}$$

これが **Born 則**です。1回の測定では 0/1 のどちらかしか得られないので、量子計算では
「**何度も実行して統計を取る**」ことで確率分布を読み取ります。下では `shots=2000` を指定します。これは
**同じ回路を 2000 回実行**し、毎回得られる 0/1 の**度数分布（何回0・何回1だったか）を確率とみなす**という意味です。
`shots` を増やすほど、その頻度は厳密確率に近づきます。実際にサンプリングしてみましょう。
"""))

    cells.append(code(r"""
# Exact probabilities of |+> = H|0>
dev = qml.device("default.qubit", wires=1)
@qml.qnode(dev)
def plus_probs():
    qml.Hadamard(0)
    return qml.probs(wires=0)
print("exact probabilities of |+>:", np.round(plus_probs(), 3))

# Now *sample* by running the circuit many times (finite shots)
shots = 2000
dev_shots = qml.device("default.qubit", wires=1, shots=shots)
@qml.qnode(dev_shots)
def plus_sample():
    qml.Hadamard(0)
    return qml.sample(wires=0)
samples = plus_sample()
counts = np.bincount(samples, minlength=2) / shots
fig, ax = qml.draw_mpl(plus_sample)(); ax.set_title("Circuit: H on |0>, then measure"); plt.show()
plot_probs(counts, ["0", "1"], title=f"Measuring |+> with {shots} shots (Born rule)")
"""))

    cells.append(md(r"""
**結果の読み解き**: 厳密確率は $[0.5, 0.5]$。有限の `shots`（2000回）でサンプリングすると、ちょうど 0.5 ではなく**わずかにばらつき**ます（統計誤差 $\sim 1/\sqrt{\text{shots}}$）。
実機の量子コンピュータはまさにこの「サンプリング」しかできないため、欲しい量を**期待値や頻度**として読み取ります。`shots` を増やすほど真の確率に近づきます。
"""))

    # ---------- 6. quantum RNG ----------
    cells.append(md(r"""
## 6. 量子乱数生成器 — たった1ゲートの「真の乱数」

「$|0\rangle$ に $H$ をかけて測定する」だけで、0/1 が等確率で出る**真の乱数**が作れます。
古典の擬似乱数と違い、結果は測定するまで原理的に決まっていません。
（※本ハンズオンはシミュレータ実行のため、内部的には擬似乱数で再現されます。実機では原理的に真の乱数になります。）
"""))

    cells.append(code(r"""
shots = 1000
dev_rng = qml.device("default.qubit", wires=1, shots=shots)
@qml.qnode(dev_rng)
def quantum_rng():
    qml.Hadamard(0)             # superposition
    return qml.sample(wires=0)  # measure -> 0 or 1
bits = quantum_rng()
counts = np.bincount(bits, minlength=2)
print("first 30 random bits:", bits[:30])
plot_probs(counts / shots, ["0", "1"], title=f"Quantum random numbers ({shots} shots)")
"""))

    cells.append(md(r"""
**結果の読み解き**: 出力ビット列に規則性はなく、0/1 がほぼ半々で出ています。仕組みはこうです——
$|0\rangle$ に $H$ をかけて赤道上の $|+\rangle$（0と1の重ね合わせ）に移し、Z基底で測定すると 0/1 が等確率で**ランダムに収縮**します。
ここで本質的なのは、**測定するまで結果が原理的に決まっていない**点です。古典の擬似乱数は「初期シードから計算で生成される＝原理的には予測可能」ですが、量子乱数は測定前に答えが存在しません。
だから（実機では）**真の乱数**になります。たった1ゲートで乱数源になる、重ね合わせと測定の最小の応用例です。
"""))

    # ---------- 7. superposition & interference ----------
    cells.append(md(r"""
## 7. 重ね合わせと干渉

$H|0\rangle=|+\rangle$ と $H|1\rangle=|-\rangle$ は、$Z$ 基底（0/1）で測ると**どちらも 50:50** で区別できません。

$$|+\rangle=\tfrac{1}{\sqrt2}(|0\rangle+|1\rangle),\qquad |-\rangle=\tfrac{1}{\sqrt2}(|0\rangle-|1\rangle)$$

違いは**相対位相**（$+$ か $-$）にあります（§1・§4.5 で見た「位相だけの違い」）。これを引き出すには、測定の前にもう一度 $H$ をかけます（＝「$X$ 基底で測る」）。
すると $|+\rangle$ は必ず 0、$|-\rangle$ は必ず 1 になり、**干渉**で位相情報が現れます。
これが講義の主張「**量子の速さの源は*同時計算*ではなく*干渉***」の最小デモです。
"""))

    cells.append(code(r"""
dev = qml.device("default.qubit", wires=1)

# Z-basis measurement: |+> and |-> look identical (50:50)
@qml.qnode(dev)
def z_basis(prep_minus):
    qml.Hadamard(0)        # make |+>
    if prep_minus:
        qml.PauliZ(0)      # |+> -> |->
    return qml.probs(wires=0)

# X-basis measurement: apply H again before measuring
@qml.qnode(dev)
def x_basis(prep_minus):
    qml.Hadamard(0)
    if prep_minus:
        qml.PauliZ(0)
    qml.Hadamard(0)        # rotate the X-basis onto the Z-basis, then measure
    return qml.probs(wires=0)

print("Z-basis  |+>:", np.round(z_basis(False), 2), " |->:", np.round(z_basis(True), 2), " (indistinguishable)")
print("X-basis  |+>:", np.round(x_basis(False), 2), " |->:", np.round(x_basis(True), 2), " (now distinguishable!)")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
for ax, (title, fn) in zip(axes, [("Z-basis (looks 50:50)", z_basis), ("X-basis (phase revealed)", x_basis)]):
    width = 0.35
    ax.bar(np.arange(2) - width/2, fn(False), width, label="|+>", color="#4472C4")
    ax.bar(np.arange(2) + width/2, fn(True),  width, label="|->", color="#E8743B")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["0", "1"]); ax.set_ylim(0, 1.05)
    ax.set_xlabel("Measurement outcome"); ax.set_ylabel("Probability"); ax.set_title(title); ax.legend()
plt.tight_layout(); plt.show()
"""))

    cells.append(md(r"""
**結果の読み解き**: Z基底では $|+\rangle$ と $|-\rangle$ が**同じ 50:50** で区別できません。ところが測定前に $H$ を入れて X基底で測ると、$|+\rangle\to$ 必ず 0、$|-\rangle\to$ 必ず 1 と**完全に分離**します。
同じ確率分布に隠れていた**位相情報**が、$H$ による**干渉**で引き出された——量子アルゴリズムが古典に勝つ仕掛けの本質はこの「干渉の設計」です。
"""))

    # ---------- 8. tensor product / 2 qubits / exponential ----------
    cells.append(md(r"""
## 8. テンソル積と2量子ビット

量子ビットを増やすと、状態空間は**テンソル積**で広がります。2量子ビットなら次元は $2^2=4$:

$$|00\rangle=\begin{pmatrix}1\\0\\0\\0\end{pmatrix},\quad
|01\rangle=\begin{pmatrix}0\\1\\0\\0\end{pmatrix},\quad
|10\rangle=\begin{pmatrix}0\\0\\1\\0\end{pmatrix},\quad
|11\rangle=\begin{pmatrix}0\\0\\0\\1\end{pmatrix}$$

2量子ビットゲートの代表が **CNOT**（制御NOT）です。制御ビットが 1 のとき、標的ビットを反転します。

$$\mathrm{CNOT}=\begin{pmatrix}1&0&0&0\\0&1&0&0\\0&0&0&1\\0&0&1&0\end{pmatrix}$$
"""))

    cells.append(code(r"""
# Tensor product numerically: |1> (x) |+>
ket1    = np.array([0, 1])
ketplus = np.array([1, 1]) / np.sqrt(2)
print("|1> (x) |+> =", np.round(np.kron(ket1, ketplus), 3), " (order: 00, 01, 10, 11)")

# A 2-qubit circuit and its diagram
dev2 = qml.device("default.qubit", wires=2)
@qml.qnode(dev2)
def two_qubit_demo():
    qml.PauliX(0)          # qubit 0 -> |1>
    qml.Hadamard(1)        # qubit 1 -> |+>
    qml.CNOT(wires=[0, 1]) # control = q0 (=1) flips q1
    return qml.probs(wires=[0, 1])
print("probs (00,01,10,11):", np.round(two_qubit_demo(), 3))

fig, ax = qml.draw_mpl(two_qubit_demo)()
ax.set_title("A 2-qubit circuit (X, H, CNOT)")
plt.show()
"""))

    cells.append(md(r"""
### 量子ビット数と「指数的な広がり」 $2^n$

一般に $n$ 量子ビットの状態ベクトルは $2^n$ 個の複素数で表されます。**これが「指数的な表現力」の源**であり、同時に古典コンピュータでのシミュレーションを難しくする理由です。

$$1\ \text{qubit} \to 2,\quad 2 \to 4,\quad 3 \to 8,\quad \dots,\quad n \to 2^{\,n}$$

どれくらい急に増えるか、実際にプロットしてみましょう。
"""))

    cells.append(code(r"""
# How fast does the state-vector dimension 2^n grow?
ns = np.arange(1, 21)
dims = 2 ** ns
fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.semilogy(ns, dims, "o-", color="#4472C4")
for n in [1, 5, 10, 20]:
    ax.annotate(f"2^{n} = {2**n:,}", (n, 2**n), textcoords="offset points",
                xytext=(6, 4), fontsize=8, color="#1f4e79")
ax.set_xlabel("number of qubits  n")
ax.set_ylabel("state-vector dimension  2^n  (log scale)")
ax.set_title("State space grows exponentially with the number of qubits")
ax.grid(alpha=0.3, which="both")
plt.tight_layout(); plt.show()

print("10 qubits ->", f"{2**10:,}", "complex amplitudes")
print("50 qubits ->", f"{2**50:,}", "(~1.1e15) -> too large for a classical computer to even store")
"""))

    cells.append(md(r"""
**結果の読み解き**: 縦軸は対数スケールなのに直線に乗る＝**指数増加**です。50量子ビットで約 $10^{15}$ 個の複素数となり、古典計算機ではメモリに収まりません。
「量子ビットを増やすだけで状態空間が指数的に広がる」——これが量子計算の表現力の源泉であり、なぜ大規模な量子状態を古典で真似るのが難しいのかの理由でもあります。
"""))

    # ---------- 9. entanglement ----------
    cells.append(md(r"""
## 9. 量子もつれ (エンタングルメント) — Bell 状態

**もつれ**とは、「全体の状態が、個々の量子ビットの状態の積（テンソル積）に分解できない」相関のことです。代表が **Bell 状態**:

$$|\Phi^+\rangle=\frac{1}{\sqrt2}\big(|00\rangle+|11\rangle\big)$$

これは $|\psi_A\rangle\otimes|\psi_B\rangle$ の形に**絶対に書けません**。作り方は「$H$ で重ね合わせ → CNOT」だけ:

$$|00\rangle \xrightarrow{\ H\otimes I\ }\tfrac{1}{\sqrt2}(|00\rangle+|10\rangle)\xrightarrow{\ \mathrm{CNOT}\ }\tfrac{1}{\sqrt2}(|00\rangle+|11\rangle)$$

測定すると **00 か 11 しか出ません**（01, 10 は出ない）。つまり一方を測れば他方も即座に確定します。これが量子機械学習の「表現力」の核心です。

> 注意: もつれがあっても**超光速通信はできません**（no-communication 定理）。
"""))

    cells.append(code(r"""
shots = 2000
dev2 = qml.device("default.qubit", wires=2, shots=shots)
@qml.qnode(dev2)
def bell_state():
    qml.Hadamard(0)
    qml.CNOT(wires=[0, 1])
    return qml.sample(wires=[0, 1])
samples = bell_state()                       # shape (shots, 2)
keys = [f"{a}{b}" for a, b in samples]
labels4 = ["00", "01", "10", "11"]
counts = np.array([keys.count(k) for k in labels4]) / shots
plot_probs(counts, labels4, title=f"Bell state |Phi+> measured ({shots} shots): only 00 & 11")

# Correlation: the two qubits ALWAYS agree
agree = np.mean(samples[:, 0] == samples[:, 1])
print(f"fraction of shots where the two qubits agree: {agree:.3f}  (=1.0 => perfectly correlated)")

# Circuit diagram (exact device, no shots)
dev2_exact = qml.device("default.qubit", wires=2)
@qml.qnode(dev2_exact)
def bell_diagram():
    qml.Hadamard(0); qml.CNOT(wires=[0, 1]); return qml.probs(wires=[0, 1])
fig, ax = qml.draw_mpl(bell_diagram)()
ax.set_title("Bell state preparation: H then CNOT")
plt.show()
"""))

    cells.append(md(r"""
**結果の読み解き**: 測定結果は **00 と 11 のみ**（各 ~50%）で、01・10 はほぼ 0。2つの量子ビットは**常に一致**（agree = 1.000）しました。
片方を測れば、もう片方は測る前から答えが確定している——これが「もつれ」です。$H$ と CNOT のたった2ゲートで、分解不可能な相関が作れました。
"""))

    cells.append(md(r"""
### 体験コーナー — 別のBell状態を作ってみよう

最初に $X$ や $Z$ を足すと、4種類のBell状態（$|\Phi^\pm\rangle, |\Psi^\pm\rangle$）が作れます。`pre0`/`pre1` を変えて、測定分布がどう変わるか試してみましょう。
"""))

    cells.append(code(r"""
# === TRY IT YOURSELF ===  add a gate before the Bell circuit and see what changes
pre0 = "I"     # allowed: "I" (none), "X", or "Z"  -- applied to qubit 0 before H
pre1 = "I"     # allowed: "I" (none), "X", or "Z"  -- applied to qubit 1 before CNOT
# ----------------------------------------------------
assert pre0 in ("I", "X", "Z") and pre1 in ("I", "X", "Z"), "pre0/pre1 must be 'I', 'X', or 'Z'"
def apply_named(g, w):
    {"I": lambda: None, "X": lambda: qml.PauliX(w), "Z": lambda: qml.PauliZ(w)}[g]()

shots = 2000
dev_b = qml.device("default.qubit", wires=2, shots=shots)
@qml.qnode(dev_b)
def custom_bell():
    apply_named(pre0, 0); apply_named(pre1, 1)
    qml.Hadamard(0)
    qml.CNOT(wires=[0, 1])
    return qml.sample(wires=[0, 1])
s = custom_bell()
keys = [f"{a}{b}" for a, b in s]
labels4 = ["00", "01", "10", "11"]
counts = np.array([keys.count(k) for k in labels4]) / shots
plot_probs(counts, labels4, title=f"Bell variant (pre0={pre0}, pre1={pre1})")
print("try e.g. pre0='X' -> outcomes flip to 01 & 10 (the |Psi> family)")
"""))

    cells.append(md(r"""
**読み解き — 4種類のBell状態**: $H$＋CNOT の前に1ゲート足すだけで、もつれの「相関の型」が切り替わります。

$$|\Phi^+\rangle=\tfrac{1}{\sqrt2}(|00\rangle+|11\rangle),\quad
  |\Phi^-\rangle=\tfrac{1}{\sqrt2}(|00\rangle-|11\rangle),\quad
  |\Psi^+\rangle=\tfrac{1}{\sqrt2}(|01\rangle+|10\rangle),\quad
  |\Psi^-\rangle=\tfrac{1}{\sqrt2}(|01\rangle-|10\rangle)$$

- `pre0="I", pre1="I"`（既定）→ $|\Phi^+\rangle$：**00 と 11**（2つは一致）。
- `pre0="X"` → 入力が $|0\rangle\to|1\rangle$ になり、$H$＋CNOT 後に **01 と 10**（$|\Psi\rangle$ 系：2つは反対）に切り替わります。
- `pre0="Z"`（や `pre1="Z"`）→ 測定分布（00/11 の割合）は**変わりません**。$Z$ は**符号（位相）**を変えて $|\Phi^+\rangle\to|\Phi^-\rangle$ にするだけで、§7 で見たとおりこの違いは Z基底の頻度には現れないからです。

「測定の頻度を変えるゲート」と「位相だけを変えるゲート」の違いが、2量子ビットでも一貫していることを確認できます。
"""))

    cells.append(md(r"""
## 10. まとめ & PART B へ

このPARTで動かしたこと:

- 量子ビット＝**長さ1の複素ベクトル**、ゲート＝それを回す**ユニタリ行列**（パウリ $X,Y,Z$ は $180^\circ$ 回転、$R_X,R_Y,R_Z$ は任意角の回転）
- $H$ で**重ね合わせ**（赤道へ）、測定で **Born則**の確率、相対位相は**干渉**で引き出せる
- 量子ビットを増やすと次元は $2^n$（**指数的な表現力**）、$H$＋CNOT で**もつれ**

次の **PART B** では、これらを部品にして「**学習する量子回路**（量子機械学習）」を作り、
最後に講師の原著 **QTFPred**（量子機械学習でゲノムの転写因子結合を予測）の量子回路を実際に動かします。
**鍵は §4 で見た回転ゲートの角度 $\theta$**——あれが「学習するパラメータ」になります。

### さらに学ぶ（PART A の参考）
- Nielsen & Chuang, *Quantum Computation and Quantum Information*, Cambridge (2010) — 量子計算の標準教科書
- 東京大学 ICEPP「量子コンピューティング・ワークブック」 <https://utokyo-icepp.github.io/qc-workbook/ja/> — 日本語の体系的入門
- PennyLane 公式デモ集 <https://pennylane.ai/qml/> — 本ハンズオンの土台
""" + LINKS_FOOTER))

    return cells


# ============================================================
# PART B : Quantum machine learning
# ============================================================
def build_part_b():
    cells = []

    cells.append(md(r"""
# 量子機械学習ハンズオン (PART B)
## 〜 学習する量子回路から QTFPred へ 〜

**生化学若い研究者の会 九州支部 × 日本生化学会九州支部例会**
2026年6月28日 @ J:COM ホルトホール大分 ／ 講師: 松原 太一 (博士(理学))

PART A で学んだ重ね合わせ・もつれ・測定を部品に、ここでは「**パラメータを学習する量子回路**」を作ります。
題材は機械学習の王道タスクである「**関数の近似（回帰）**」で、入力・出力・モデル・学習する場所を一つずつ明確にしながら進みます。
最後に、講師の原著 **QTFPred**（*Briefings in Bioinformatics*, 2025）の量子畳み込み回路を**実装そのままの構成で**動かします。

> **進め方**: 上のセルから順に実行してください。**再起動不要・上から一度で全部動きます**。PART A を未受講でも単体で動きます。
> PART A より少し難しいので、各ブロックの冒頭で「**いま全体のどこを・なぜやっているか**」を必ず示します。

### このPARTで学ぶこと（この順番で積み上げます）
1. 量子機械学習と量子回路学習 (QCL) の4ステップ、ニューラルネットとの対応
2. データの **Angle encoding**（古典データを量子状態に載せる）
3. **変分量子回路**（学習するパラメータ＝回転角）
4. 期待値測定と**勾配学習**（なぜ学習できるのか）
5. **回帰タスクの実装**：非線形関数 $\sin(2\pi x)$ を量子回路で近似（train/test 分割・訓練ログ・学習曲線・**未知データでの評価**）
6. **QTFPred の量子畳み込み回路**（4量子ビット, 36パラメータ）を実機構成で再現
7. なぜ少データで頑健なのか（誠実な現状認識）
"""))

    # ---------- 0. setup ----------
    cells.append(md(r"""
## 0. 環境セットアップ

PART A と同じく **PennyLane** を使います。加えて、機械学習の最適化に **PyTorch**（Colab 標準搭載）を使います。
**下の2セルを順に実行**してください。
"""))

    cells.append(code(r"""
# PennyLane (PyTorch & NumPy are pre-installed on Colab)
!pip install -q pennylane==0.42.3
"""))

    cells.append(code(r"""
import warnings
warnings.filterwarnings("ignore")

%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
import torch
import pennylane as qml

torch.manual_seed(0)
np.random.seed(0)
print("PennyLane:", qml.version(), "| NumPy:", np.__version__, "| PyTorch:", torch.__version__)
"""))

    # ---------- 1. QCL ----------
    cells.append(md(r"""
## 1. 量子機械学習と量子回路学習 (QCL)

ふつうのニューラルネット (NN) は「パラメータ $W$ を持つ関数 $y=f(Wx+b)$」を、損失 $L(\theta)$ の**勾配降下**で学習します。

$$\theta \leftarrow \theta - \eta\,\nabla_\theta L(\theta)$$

**量子回路学習 (Quantum Circuit Learning, QCL; Mitarai et al. 2018)** は、量子回路を
「パラメータ付きの学習可能な関数」とみなす枠組みで、次の4ステップを回します。

1. **エンコード**: 古典データ $x$ を量子状態 $|\phi(x)\rangle$ にする
2. **変分回路**: 学習するパラメータ $\theta$ を持つユニタリ $U(\theta)$ を作用
3. **測定**: 観測量の期待値を出力 $f(x,\theta)=\langle\phi(x)|U^\dagger(\theta)\,O\,U(\theta)|\phi(x)\rangle$
4. **最適化**: 損失 $L(\theta)$ を古典オプティマイザで最小化 → 2 へ戻る

NN との対応は「**学習するパラメータ＝回転ゲートの角度**」「**層＝ゲートの列**」です。下に流れ図を描きます。
"""))

    cells.append(code(r"""
# A simple schematic of the QCL loop
fig, ax = plt.subplots(figsize=(9, 2.6))
ax.axis("off")
boxes = ["classical\ndata x", "1. Encode\n|phi(x)>", "2. Variational\nU(theta)", "3. Measure\n<O>", "4. Classical\noptimizer"]
xs = np.linspace(0.04, 0.80, len(boxes))
for x, t in zip(xs, boxes):
    ax.add_patch(plt.Rectangle((x, 0.40), 0.14, 0.34, facecolor="#E8F1FB", edgecolor="#4472C4"))
    ax.text(x + 0.07, 0.57, t, ha="center", va="center", fontsize=9)
for i in range(len(xs) - 1):
    ax.annotate("", xy=(xs[i+1], 0.57), xytext=(xs[i] + 0.14, 0.57),
                arrowprops=dict(arrowstyle="->", color="#333"))
ax.annotate("", xy=(xs[2] + 0.07, 0.40), xytext=(xs[4] + 0.07, 0.40),
            arrowprops=dict(arrowstyle="->", color="#E8743B", connectionstyle="arc3,rad=-0.45"))
ax.text((xs[2] + xs[4]) / 2 + 0.07, 0.12, "update theta (gradient descent)",
        ha="center", fontsize=8, color="#E8743B")
ax.set_xlim(0, 1.05); ax.set_ylim(0, 0.85)
ax.set_title("Quantum Circuit Learning (QCL) loop")
plt.tight_layout(); plt.show()
"""))

    cells.append(md(r"""
**読み解き**: 青い4つの箱が「順方向」（データ→予測）、オレンジの矢印が「逆方向」（勾配でパラメータ更新）です。
これは NN の順伝播・逆伝播とまったく同じループで、**違いは順方向の中身が量子回路**という点だけ。
§2〜§4 でこの4ステップを一つずつ作り、§5 で本物の学習タスクに組み上げます。
"""))

    # ---------- 2. angle encoding ----------
    cells.append(md(r"""
## 2. データエンコーディング — Angle encoding（4ステップの①）

まず「①エンコード」です。古典データを量子状態に「載せる」方法は性能を左右します。最も基本的なのが **Angle encoding**：特徴 $x_i\in[0,1]$ を回転角に使います。

$$|\phi(x_i)\rangle=R_Y(\pi x_i)\,|0\rangle=\cos\frac{\pi x_i}{2}\,|0\rangle+\sin\frac{\pi x_i}{2}\,|1\rangle$$

PART A の §4 で見た $R_Y$（Y軸まわりの回転）そのものです。**複数の異なる特徴** $x_1,\dots,x_n$ があるときは、各特徴を各量子ビットに1つずつ載せ、テンソル積で

$$|\psi_{\text{in}}\rangle=\bigotimes_i |\phi(x_i)\rangle$$

となります（$x_i$ は実数の特徴量で、計算基底ケット $|x\rangle$ とは別物です）。QTFPred もこの $R_Y(\pi x)$ による angle encoding を使っています。

> 補足: 載せ方には2通りあります——(i)**異なる特徴**を各ビットに1つずつ（上の一般形）、(ii)**1つのスカラー**を複数ビットに**同じ値で複製**。(ii) は表現力を上げるための戦略で、§5 の回帰タスク（入力が1次元）ではこちらを使います。
"""))

    cells.append(code(r"""
# Encode a single feature x into R_Y(pi*x)|0> and see where it lands on the Bloch sphere
def bloch_coords(state):
    a, b = complex(state[0]), complex(state[1])
    return np.array([2*(a.conjugate()*b).real, 2*(a.conjugate()*b).imag, abs(a)**2 - abs(b)**2])

dev1 = qml.device("default.qubit", wires=1)
@qml.qnode(dev1)
def encode(x):
    qml.RY(np.pi * x, wires=0)
    return qml.state()

xs = [0.0, 0.25, 0.5, 0.75, 1.0]
fig = plt.figure(figsize=(5.2, 5.2)); ax = fig.add_subplot(111, projection="3d")
u, v = np.mgrid[0:2*np.pi:25j, 0:np.pi:13j]
ax.plot_wireframe(np.cos(u)*np.sin(v), np.sin(u)*np.sin(v), np.cos(v), color="0.85", lw=0.4)
colors = plt.cm.viridis(np.linspace(0, 1, len(xs)))
for x, c in zip(xs, colors):
    bv = bloch_coords(encode(x))
    ax.quiver(0, 0, 0, bv[0], bv[1], bv[2], color=c, lw=2.5, arrow_length_ratio=0.12)
    ax.text(1.15*bv[0], 1.15*bv[1], 1.15*bv[2], f"x={x}", color=c, fontsize=9)
ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
ax.set_xlabel("<X>"); ax.set_ylabel("<Y>"); ax.set_zlabel("<Z>")
ax.set_title("Angle encoding: x -> R_Y(pi*x)|0>"); ax.set_box_aspect([1, 1, 1])
plt.tight_layout(); plt.show()
"""))

    cells.append(md(r"""
**読み解き**: $x=0$ は北極（$|0\rangle$）、$x=1$ は南極（$|1\rangle$）に対応し、$x$ を $0\to1$ と動かすと状態が**子午線に沿って連続的に移動**します。
つまり「データの値」が「ブロッホ球上の位置」に変換されました。これがエンコードの意味です。
"""))

    # ---------- 3. variational circuit ----------
    cells.append(md(r"""
## 3. 変分量子回路 (4ステップの②)

エンコードした状態に、**学習するパラメータ $\theta$ を持つユニタリ $U(\theta)$** を作用させます（②）。
本ハンズオンでは PennyLane の `StronglyEntanglingLayers`（**回転ゲート＋CNOT のもつれ層**）を使います。これは QTFPred の変分回路と同じ部品です。
最後に量子ビットの $\langle\sigma_z\rangle$（期待値, $[-1,1]$）を読み出します（③の準備）。

**学習するパラメータがどこにあるか**を意識してください：`StronglyEntanglingLayers` の中の**各回転ゲートの角度**が $\theta$ で、これを後で勾配降下で動かします。
"""))

    cells.append(code(r"""
n_qubits = 2
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev)
def vqc(x, weights):
    qml.AngleEmbedding(np.pi * x, wires=range(n_qubits), rotation="Y")  # (1) encode
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))        # (2) variational U(theta)
    return qml.expval(qml.PauliZ(0))                                    # (3) measure <Z> on qubit 0

shape = (2, n_qubits, 3)                          # (n_layers, n_wires, 3 rotation angles)
init_w = np.random.uniform(0, 2*np.pi, shape)
x_demo = np.array([0.3, 0.8])
print("output <Z> for x =", x_demo, "->", round(float(vqc(x_demo, init_w)), 4))
print("number of trainable parameters (theta):", init_w.size)

fig, ax = qml.draw_mpl(vqc)(x_demo, init_w)
ax.set_title("Variational circuit: AngleEmbedding + StronglyEntanglingLayers")
plt.show()
"""))

    cells.append(md(r"""
**読み解き**: 回路図の左側がエンコード（$R_Y$）、その右の繰り返しブロックが変分層（回転＋CNOT）です。
この回路は今ランダムな角度 $\theta$（全 12 個）を持ち、入力 $x$ に対して1つの実数 $\langle Z\rangle\in[-1,1]$ を返す**関数**になっています。
あとはこの $\theta$ を「良い予測をするように」調整すれば学習完了——その「調整できる根拠」が次の §4 です。
"""))

    # ---------- 4. expectation & gradient ----------
    cells.append(md(r"""
## 4. 期待値測定と勾配学習 (4ステップの③④)

回路の出力は期待値 $f(x,\theta)=\langle\sigma_z\rangle\in[-1,1]$ という**滑らかな関数**です。
だから損失 $L(\theta)$ を $\theta$ で微分でき、勾配降下で学習できます
（量子回路の勾配は「パラメータシフト則」で厳密に計算できますが、本ハンズオンでは PennyLane / PyTorch に自動でやってもらいます）。
最も簡単な例 $f(\theta)=\langle Z\rangle=\cos\theta$ では、勾配は $-\sin\theta$ になるはずです。確かめてみましょう。
"""))

    cells.append(code(r"""
# For this standalone illustration we use PennyLane's built-in autograd + qml.grad,
# which is the most direct way to *see* the gradient. (In the training task of section 5
# we let PyTorch handle the same gradients automatically via qml.qnn.TorchLayer.)
from pennylane import numpy as pnp
dev1 = qml.device("default.qubit", wires=1)
@qml.qnode(dev1, interface="autograd")
def f(theta):
    qml.RY(theta, wires=0)
    return qml.expval(qml.PauliZ(0))     # = cos(theta)

thetas = np.linspace(0, 2*np.pi, 50)
vals  = [float(f(t)) for t in thetas]
grads = [float(qml.grad(f)(pnp.array(t, requires_grad=True))) for t in thetas]

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(thetas, vals,  label="f(theta) = <Z> = cos(theta)", color="#4472C4")
ax.plot(thetas, grads, label="df/dtheta (auto-grad) = -sin(theta)", color="#E8743B", ls="--")
ax.set_xlabel("theta (rad)"); ax.set_ylabel("value")
ax.set_title("A quantum circuit output and its gradient"); ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
"""))

    cells.append(md(r"""
**読み解き**: 自動微分で得た勾配（オレンジ破線）が、解析解 $-\sin\theta$ と**ぴったり一致**しました。
量子回路の出力は $\theta$ について滑らかに微分できる——だから NN とまったく同じ要領で**勾配降下**が回せます。
これで4ステップ（エンコード→変分→測定→最適化）が揃いました。次節で実際のタスクに組み上げます。
"""))

    # ---------- 5. NEW regression task ----------
    cells.append(md(r"""
## 5. 実装：量子回路で「非線形関数」を近似する（回帰）

ここまでの部品を**1つの学習タスク**に組み上げます。まずタスクを明確に定義します。

| 項目 | 内容 |
|------|------|
| **解きたいこと** | 1次元の非線形関数 $f(x)=\sin(2\pi x)$ を、観測データ $\{(x_i, y_i)\}$ から学習（**回帰**） |
| **入力** | スカラー $x\in[0,1]$ |
| **出力** | 実数の予測値 $\hat y(x)\approx f(x)$ |
| **モデル** | $x$ を **4量子ビットに angle encoding** → **変分回路 $U(\theta)$** → 各量子ビットの $\langle Z\rangle$（4つ）→ **古典の線形層**で1つの実数に |
| **学習するパラメータ** | 変分回路の**回転角 $\theta$**（量子側）＋ 読み出し線形層の重み（古典側のごく少数） |
| **損失** | 平均二乗誤差 (MSE) |
| **最適化** | PyTorch の Adam（勾配降下） |
| **評価** | データを **訓練用 / テスト用に分割**。学習は訓練用だけで行い、**学習中に一度も見せていない held-out テストデータ**で予測精度（test MSE）を測る＝**未知データへの汎化**を評価 |

> **重要（なぜ分けるのか）**: 学習に使ったデータ（既知）を当てられても意味がありません。機械学習で本当に知りたいのは
> 「**まだ見ていないデータをどれだけ当てられるか**」です。そこで全データの一部を **テスト用に取り分け（held-out）**、
> 学習にはいっさい使わず、最後の評価だけに使います。train と test の両方の誤差を見れば、丸暗記（過学習）か汎化かも判別できます。

**ポイント（量子パラメータの居場所）**: 学習で動くのは主に `StronglyEntanglingLayers` の中の回転角 $\theta$ です。
最後の線形層は「4つの $\langle Z\rangle$ をどう混ぜて1つの出力にするか」を担う**古典の読み出し**で、QTFPred の「量子畳み込み＋古典層」の縮図にもなっています。

> なぜ4量子ビットに同じ $x$ を載せるの？ これは §2 で触れた load 方 (ii)（**1スカラーを複数ビットに複製**）です。
> 入力 $x$ は1次元なので異なる特徴を各ビットに割り当てる必要はありませんが、1量子ビットだと出力は $\cos$ 程度の単純な形しか作れません。
> 同じ $x$ を複数の量子ビットに載せて干渉させると、表現できる関数の「波の細かさ」が増え、$\sin(2\pi x)$ のような形も近似できます。
"""))

    cells.append(code(r"""
# ---- (1) data : noisy samples of f(x) = sin(2*pi*x), split into TRAIN and held-out TEST ----
np.random.seed(0)                                       # fix the noise so results are reproducible
def target_fn(x):
    return np.sin(2 * np.pi * x)

n_data = 60
x_all = np.linspace(0.0, 1.0, n_data)
y_all = target_fn(x_all) + 0.05 * np.random.randn(n_data)      # noisy observations

# hold out ~30% of the points as TEST data that the model will NEVER see during training
rng = np.random.RandomState(1)
perm = rng.permutation(n_data)
n_test = 18
test_idx  = np.sort(perm[:n_test])
train_idx = np.sort(perm[n_test:])
x_train, y_train = x_all[train_idx], y_all[train_idx]   # used to fit the model
x_test,  y_test  = x_all[test_idx],  y_all[test_idx]    # held out: used only to evaluate
print(f"{len(x_train)} training points  |  {len(x_test)} held-out test points (unseen during training)")

# ---- (2) model : 4-qubit quantum circuit (theta) + a tiny classical linear readout ----
n_qubits = 4
n_layers = 4
dev = qml.device("default.qubit", wires=n_qubits)

def circuit(inputs, weights):
    qml.AngleEmbedding(inputs * np.pi, wires=range(n_qubits), rotation="Y")  # (1) encode same x on all wires
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))             # (2) variational U(theta)
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]              # (3) measure 4 expectation values

qnode = qml.QNode(circuit, dev, interface="torch")

class QuantumRegressor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q = qml.qnn.TorchLayer(qnode, {"weights": (n_layers, n_qubits, 3)})  # quantum theta
        self.readout = torch.nn.Linear(n_qubits, 1)                               # classical readout
    def forward(self, x):
        return self.readout(self.q(x)).reshape(-1)

model = QuantumRegressor()
n_q = sum(p.numel() for n, p in model.named_parameters() if n.startswith("q."))
n_c = sum(p.numel() for n, p in model.named_parameters() if n.startswith("readout"))
print(f"trainable params: quantum theta = {n_q}, classical readout = {n_c}, total = {n_q + n_c}")

# feed the SAME scalar x to all 4 wires -> input matrix of shape (n_points, n_qubits)
def to_input(x):
    return torch.tensor(np.tile(np.asarray(x).reshape(-1, 1), (1, n_qubits)), dtype=torch.float32)
X_train, y_tr = to_input(x_train), torch.tensor(y_train, dtype=torch.float32)
X_test,  y_te = to_input(x_test),  torch.tensor(y_test,  dtype=torch.float32)

# draw the circuit once so we can see what is being trained
fig, ax = qml.draw_mpl(qnode)(X_train[0], model.q.weights.detach().numpy())
ax.set_title("Quantum regression circuit (4 qubits): encode x -> U(theta) -> 4x <Z>")
plt.show()
"""))

    cells.append(code(r"""
# ---- (3) train : fit on the TRAINING set only; track loss on TRAIN and held-out TEST ----
opt = torch.optim.Adam(model.parameters(), lr=0.05)
loss_fn = torch.nn.MSELoss()
n_epochs = 200
hist_train, hist_test = [], []
print("training log (MSE on train  /  MSE on held-out test):")
for epoch in range(1, n_epochs + 1):
    opt.zero_grad()
    train_loss = loss_fn(model(X_train), y_tr)     # gradient step uses TRAIN data only
    train_loss.backward(); opt.step()
    with torch.no_grad():
        test_loss = loss_fn(model(X_test), y_te)   # evaluate on UNSEEN test data (no gradient)
    hist_train.append(train_loss.item()); hist_test.append(test_loss.item())
    if epoch == 1 or epoch % 20 == 0:
        print(f"  epoch {epoch:3d}/{n_epochs}   train MSE = {train_loss.item():.4f}   test MSE = {test_loss.item():.4f}")
print(f"\nFINAL   train MSE = {hist_train[-1]:.4f}   |   test MSE (unseen data) = {hist_test[-1]:.4f}")

# learning curve: train vs test
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(hist_train, color="#4472C4", label="train MSE")
ax.plot(hist_test,  color="#E8743B", label="test MSE (held-out)")
ax.set_xlabel("epoch"); ax.set_ylabel("MSE loss"); ax.set_yscale("log")
ax.set_title("Learning curve: train vs held-out test")
ax.legend(); ax.grid(alpha=0.3, which="both")
plt.tight_layout(); plt.show()
"""))

    cells.append(code(r"""
# ---- (4) result : prediction vs truth, showing TRAIN and held-out TEST points ----
x_grid = np.linspace(0.0, 1.0, 200)
X_grid = to_input(x_grid)
with torch.no_grad():
    y_pred = model(X_grid).numpy()
    test_mse = torch.nn.functional.mse_loss(model(X_test), y_te).item()

fig, ax = plt.subplots(figsize=(6.8, 4.2))
ax.plot(x_grid, target_fn(x_grid), color="#28A745", lw=2, label="true f(x) = sin(2 pi x)")
ax.plot(x_grid, y_pred, color="#E8743B", lw=2, ls="--", label="quantum model prediction")
ax.scatter(x_train, y_train, color="#1f4e79", s=26, zorder=5, label="train data (seen)")
ax.scatter(x_test, y_test, facecolors="none", edgecolors="#D62728", s=70, linewidths=1.8,
           zorder=6, label="test data (held-out, UNSEEN)")
ax.set_xlabel("input x"); ax.set_ylabel("output y")
ax.set_title(f"Prediction on unseen data  (held-out test MSE = {test_mse:.4f})")
ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
"""))

    cells.append(md(r"""
**結果の読み解き**:
- 学習曲線で、**train MSE（青）だけでなく test MSE（オレンジ）も一緒に下がり**、最後はほぼ同じ低い値に収束しました。これは
  **学習中に一度も見ていない held-out テストデータ**でも正しく予測できている＝**未知データに汎化できている**ことを意味します（train だけ下がって test が下がらなければ「丸暗記＝過学習」のサインです）。
- 結果プロットの**赤い白抜き○がテスト点（未知データ）**で、予測曲線（オレンジ破線）がそれらをよく通っています。タイトルの **held-out test MSE** が本当に意味のある性能指標です（訓練に使った青点を当てても意味はありません）。
- 学習されたのはほとんどが**量子回路の回転角 $\theta$** です。量子回路が「学習する関数近似器」として、未知の入力に対しても妥当な値を返せることが体感できます。
- 限界も正直に: この回路の表現力は「載せた量子ビット数」で頭打ちになり、もっと細かく振動する関数は苦手です（次の §6 の QTFPred は、データを複数回入れ直す工夫でこの表現力をさらに広げています）。
"""))

    cells.append(md(r"""
### 体験コーナー — ターゲットや回路を変えてみよう

`new_target`（近似したい関数）や `try_layers`（変分層の数）を変えて、**held-out テストデータ（未知）に対する test MSE** がどう変わるか試しましょう。
たとえば $\sin(4\pi x)$ のように波が細かくなると、同じ4量子ビットでは近似が難しくなり test MSE が悪化します（=表現力の限界）。
層を増やすと改善するか、なども確かめられます。
"""))

    cells.append(code(r"""
# === TRY IT YOURSELF ===  change the target function and/or the number of layers
new_target = lambda x: np.sin(2 * np.pi * x)     # try: np.sin(4*np.pi*x), (x-0.5)**2*4-0.5, np.sign(x-0.5)*0.8
try_layers = 4                                    # try: 2, 6
try_epochs = 150
# ----------------------------------------------------
def train_quick(target, n_layers_, epochs):
    torch.manual_seed(0)
    np.random.seed(0)     # same noise every run -> fair comparison across layer counts
    # build noisy labels for THIS target, reusing the SAME train/test split as section 5
    y_all_t = target(x_all) + 0.05 * np.random.randn(n_data)
    ytr = torch.tensor(y_all_t[train_idx], dtype=torch.float32)
    yte = torch.tensor(y_all_t[test_idx],  dtype=torch.float32)
    dev_ = qml.device("default.qubit", wires=n_qubits)
    def circ(inputs, weights):
        qml.AngleEmbedding(inputs * np.pi, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
    qn = qml.QNode(circ, dev_, interface="torch")

    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q = qml.qnn.TorchLayer(qn, {"weights": (n_layers_, n_qubits, 3)})
            self.readout = torch.nn.Linear(n_qubits, 1)
        def forward(self, x):
            return self.readout(self.q(x)).reshape(-1)
    m = M()
    o = torch.optim.Adam(m.parameters(), lr=0.05); lf = torch.nn.MSELoss()
    for _ in range(epochs):
        o.zero_grad(); lf(m(X_train), ytr).backward(); o.step()   # train on TRAIN only
    with torch.no_grad():
        test_mse = lf(m(X_test), yte).item()                      # evaluate on held-out TEST
        yp = m(X_grid).numpy()
    return test_mse, yp, y_all_t

test_mse, yp, y_all_t = train_quick(new_target, try_layers, try_epochs)
print(f"held-out test MSE = {test_mse:.4f}  (layers={try_layers}, epochs={try_epochs})")
fig, ax = plt.subplots(figsize=(6.8, 4.2))
ax.plot(x_grid, new_target(x_grid), color="#28A745", lw=2, label="target")
ax.plot(x_grid, yp, color="#E8743B", lw=2, ls="--", label="prediction")
ax.scatter(x_all[train_idx], y_all_t[train_idx], color="#1f4e79", s=20, zorder=5, label="train (seen)")
ax.scatter(x_all[test_idx], y_all_t[test_idx], facecolors="none", edgecolors="#D62728",
           s=60, linewidths=1.6, zorder=6, label="test (held-out)")
ax.set_xlabel("input x"); ax.set_ylabel("output y")
ax.set_title(f"Your experiment (layers={try_layers}, test MSE={test_mse:.4f})")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()
"""))

    # ---------- 6. QTFPred circuit ----------
    cells.append(md(r"""
## 6. QTFPred の量子畳み込み回路を動かす

§5 の「エンコード → 変分 → 測定」を発展させると、講師の原著 **QTFPred**
（*Briefings in Bioinformatics*, 2025; [GitHub](https://github.com/taichi8912/QTFPred)）の量子回路にたどり着きます。

QTFPred は DNA 配列上で TF（転写因子）の結合を**塩基解像度**で予測するモデルで、その心臓部が **1次元 量子畳み込み (quantum convolution)** です。
畳み込みフィルタを量子回路にした、と考えてください。手順は3ステップ:

- **① Encoding**: DNA 由来の特徴 $x_i$ を $R_Y(\pi x_i)$ で 4 量子ビットに angle encoding
- **② Unitary processing**: パラメータ付きユニタリ $U(\theta)$（`StronglyEntanglingLayers` ×2 ＋ **データ再投入** ＋ 最終 `Rot` 層、計 **36 パラメータ**）
- **③ Measurement**: 各量子ビットの $\langle\sigma_z\rangle$（4つの実数）を取り出して古典特徴に戻す

$$f_i(\theta)=\langle\psi_{\text{out}}|\,\sigma_z^{(i)}\,|\psi_{\text{out}}\rangle,\qquad |\psi_{\text{out}}\rangle=U(\theta)\,|\psi_{\text{in}}\rangle$$

> **データ再投入 (data re-uploading)**: ②の途中で `AngleEmbedding` を**計3回**入れ直しています。これは §5 末で触れた「表現力を広げる工夫」で、同じ入力を回路の複数箇所に注入することで、より複雑な関数を表せるようにするテクニックです。

**なぜ 4 量子ビットなのか（Kernel Division Strategy）**: 受容野 16 bp をそのまま量子化すると $2^{16}=65536$ 次元でメモリが爆発します。
そこで QTFPred は「**4量子ビットの量子畳み込み（4 bp）＋ 13 bp の古典畳み込み**」に役割分担して、この問題を回避しています。

下のセルは、QTFPred の `Structured_multi` 回路を**実装そのままの構成で**再現します
（原実装の `qml.broadcast(qml.Rot, ..., pattern="single")` は、最新版で同等な `qml.Rot` のループに置き換えています）。
"""))

    cells.append(code(r"""
# Faithful reproduction of QTFPred's "Structured_multi" quantum-convolution circuit
# (cf. QTFPred/scripts/models/quantum_model.py :: circuit_Structured_multi)
n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)

def qtfpred_circuit(inputs, weight_entangle1, weight_entangle2, weightRot1):
    inputs = inputs * np.pi
    qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")        # 1) encode
    qml.StronglyEntanglingLayers(weight_entangle1, wires=range(n_qubits))  # 2) entangle
    qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")        #    re-upload
    qml.StronglyEntanglingLayers(weight_entangle2, wires=range(n_qubits))  #    entangle
    qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")        #    re-upload
    for i in range(n_qubits):                                             #    final per-qubit Rot
        qml.Rot(weightRot1[i][0], weightRot1[i][1], weightRot1[i][2], wires=i)
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]           # 3) measure 4 values

# (a) draw the circuit with random weights
draw_qnode = qml.QNode(qtfpred_circuit, dev)
w1   = np.random.uniform(0, 2*np.pi, (1, n_qubits, 3))
w2   = np.random.uniform(0, 2*np.pi, (1, n_qubits, 3))
wrot = np.random.uniform(0, 2*np.pi, (n_qubits, 3))
demo_x = np.array([0.1, 0.9, 0.5, 0.3])
fig, ax = qml.draw_mpl(draw_qnode)(demo_x, w1, w2, wrot)
ax.set_title("QTFPred 'Structured_multi' quantum convolution (4 qubits, 36 params)")
plt.show()

# (b) wrap as a trainable Torch layer (the 'quantum convolution filter')
qnode = qml.QNode(qtfpred_circuit, dev, interface="torch")
weight_shapes = {"weight_entangle1": (1, n_qubits, 3),
                 "weight_entangle2": (1, n_qubits, 3),
                 "weightRot1": (n_qubits, 3)}
qconv = qml.qnn.TorchLayer(qnode, weight_shapes)
print(f"QTFPred quantum-conv parameters: weight_entangle1={1*n_qubits*3} + "
      f"weight_entangle2={1*n_qubits*3} + weightRot1={n_qubits*3} = "
      f"{sum(p.numel() for p in qconv.parameters())}")
print("output for demo input:", [round(float(v), 3) for v in qconv(torch.tensor(demo_x, dtype=torch.float32))])
"""))

    cells.append(md(r"""
**読み解き**: 回路図に **エンコードが3回**現れ、その間にもつれ層が挟まっているのが分かります（=データ再投入）。
学習対象は **36個のパラメータ**で、入力（4つの実数）に対して4つの $\langle Z\rangle$ を返す「**量子畳み込みフィルタ**」になっています。
§5 のモデルと骨格は同じ（エンコード→変分→4つの $\langle Z\rangle$）で、再投入と最終 `Rot` 層で表現力を高めた版です。
"""))

    cells.append(md(r"""
次に、この量子畳み込みフィルタを**トイ DNA 配列**に当てて「特徴マップ」を作ってみます。
各塩基の one-hot（4値）を 4 量子ビットに入力し、出力の4つの $\langle\sigma_z\rangle$ を並べます。

> 注: これは**各塩基を独立に変換するだけ**の簡易デモです（同じ塩基は同じ列になります）。
> 実際の QTFPred では、隣接塩基の文脈（受容野）は **13 bp の古典畳み込み**側が担い、量子層と役割分担します（Kernel Division Strategy）。
"""))

    cells.append(code(r"""
# Slide the quantum-conv filter along a toy DNA sequence (one-hot, 4 channels)
# Each base is one-hot over {A,C,G,T}; we feed those 4 values into the 4-qubit circuit
# and read out 4 quantum features per position -> a "feature map".
bases = "ACGT"
seq = "ACGTGCATTAGCACGT"                                # toy 16 bp DNA
onehot = np.array([[1.0 if b == base else 0.0 for base in bases] for b in seq])  # (16, 4)

windows = torch.tensor(onehot, dtype=torch.float32)     # one 4-qubit input per base
with torch.no_grad():
    feat = qconv(windows).numpy()                       # (16, 4): 4 quantum features per position

fig, ax = plt.subplots(figsize=(8.5, 3.4))
im = ax.imshow(feat.T, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
ax.set_yticks(range(4)); ax.set_yticklabels([f"<Z_{i}>" for i in range(4)])
ax.set_xticks(range(len(seq))); ax.set_xticklabels(list(seq))
ax.set_xlabel("DNA position (base)"); ax.set_ylabel("quantum feature")
ax.set_title("Quantum-convolution feature map over a toy DNA sequence")
plt.colorbar(im, ax=ax, label="<Z> in [-1, 1]")
plt.tight_layout(); plt.show()
print("feature map shape (positions, quantum channels):", feat.shape)
"""))

    cells.append(md(r"""
**読み解き**: 各列が DNA の1塩基、各行が4つの量子特徴 $\langle Z_i\rangle$ です。同じ塩基（例: 複数の A）は同じ色パターンになっています（この簡易デモでは塩基ごとに独立処理のため）。
本物の QTFPred では、ここに **13 bp の古典畳み込み**が前後の文脈を足し込み、量子層と古典層が協調して結合シグナルを予測します。
"""))

    # ---------- 7. robustness hypothesis ----------
    cells.append(md(r"""
## 7. なぜ少データで頑健なのか（仮説）

QTFPred の動機は「**実験データが足りない TF が多い**」という現実です（ENCODE ChIP-seq の約 45.6% が 1 万ピーク未満）。
データが少ないと古典深層学習は精度が落ちます。QTFPred の作業仮説は次の通りです。

> 量子層は、古典では模倣しにくい $2^k$ 次元の**ヒルベルト空間**の中で特徴を自然に探索でき、
> その結果、**汎化に強い表現**を獲得する。だからデータが少なくても性能が崩れにくい——**と考えられる**。

実際、極限まで間引いた条件（250 ピーク）で、QTFPred は古典手法を大きく上回りました（Pearson $r\approx 0.56$ vs $0.24$）。
49 の TF データセットで binary 92%・signal 98% が最高性能でした。

> **誠実な注記**: 上記の「頑健さの理由」は**まだ仮説段階**です。原著も "posit / potentially" と慎重に記述しています。
> また量子機械学習は万能ではなく、創薬など他分野では古典に明確には勝てていない例も多くあります。
> QTFPred の貢献は「**少データ・解釈可能性という適材適所で価値を出した**」点にあります。
"""))

    # ---------- 8. closing & references ----------
    cells.append(md(r"""
## 8. クロージング

お疲れさまでした！ PART A の「重ね合わせ・もつれ・測定」から、PART B の「学習する量子回路」、
そして実研究 **QTFPred** までを手で動かしました。

**一本道のまとめ**: 量子（重ね合わせ・もつれ）→ 量子計算（ユニタリ＋測定）→ 量子機械学習（QCL：エンコード→変分→測定→最適化）→ 生命科学応用（QTFPred）。
量子は魔法ではなく、線形代数で書ける道具です。使いどころを見極めれば、生命科学を前に進められます。

### もっと学ぶ（解説ブログ・LeapLeaper）
- [転写因子結合解析のための量子機械学習フレームワーク QTFPred — 著者解説](https://www.leapleaper.jp/2025/12/18/quantum-ml-framework4transcription-factor-binding-analysis/)
- [量子コンピューターとAI: ニューラルネットワークやLLMとの関係](https://www.leapleaper.jp/2023/08/03/quantum-computiing-and-ai/)
- [量子テレポーテーションを回路図と計算式で確認してみよう](https://www.leapleaper.jp/2023/05/25/check-quantum-teleportation-with-circuit-diagram-and-formulas/)
- [AlphaQubit: 人工知能が加速する量子コンピューター実現への道](https://www.leapleaper.jp/2025/01/09/alphaqubit-ai-accelerates-the-road2quantum-computing/)

### 参考文献（量子計算・量子機械学習の重要文献）
- **QCL（本ハンズオンの土台）**: Mitarai, Negoro, Kitagawa & Fujii, "Quantum Circuit Learning," *Phys. Rev. A* **98**, 032309 (2018). [arXiv:1803.00745](https://arxiv.org/abs/1803.00745)
- **QML レビュー**: Biamonte *et al.*, "Quantum Machine Learning," *Nature* **549**, 195–202 (2017). [arXiv:1611.09347](https://arxiv.org/abs/1611.09347)
- **変分量子アルゴリズム レビュー**: Cerezo *et al.*, "Variational Quantum Algorithms," *Nat. Rev. Phys.* **3**, 625–644 (2021). [arXiv:2012.09265](https://arxiv.org/abs/2012.09265)
- **QML 教科書**: Schuld & Petruccione, *Machine Learning with Quantum Computers*, Springer (2021).
- **データ再投入**: Pérez-Salinas *et al.*, "Data re-uploading for a universal quantum classifier," *Quantum* **4**, 226 (2020). [arXiv:1907.02085](https://arxiv.org/abs/1907.02085)
- **量子特徴空間／カーネル**: Havlíček *et al.*, "Supervised learning with quantum-enhanced feature spaces," *Nature* **567**, 209–212 (2019). [arXiv:1804.11184](https://arxiv.org/abs/1804.11184)
- **学習の課題（勾配消失）**: McClean *et al.*, "Barren plateaus in quantum neural network training landscapes," *Nat. Commun.* **9**, 4812 (2018). [arXiv:1803.11173](https://arxiv.org/abs/1803.11173)
- **NISQ 時代の位置づけ**: Preskill, "Quantum Computing in the NISQ era and beyond," *Quantum* **2**, 79 (2018). [arXiv:1801.00862](https://arxiv.org/abs/1801.00862)
- **量子計算の標準教科書**: Nielsen & Chuang, *Quantum Computation and Quantum Information*, Cambridge Univ. Press (2010).

### 引用 (QTFPred)
> Matsubara, T., *et al.* "QTFPred: robust high-performance quantum machine learning modeling that predicts main and cooperative transcription factor bindings with base resolution." *Briefings in Bioinformatics*, 26(6):bbaf604, 2025. DOI: [10.1093/bib/bbaf604](https://doi.org/10.1093/bib/bbaf604)
""" + LINKS_FOOTER))

    return cells


def write_notebook(cells, path, title):
    nb = nbf.v4.new_notebook()
    # Assign deterministic cell ids (nbformat would otherwise generate random ids each
    # run, producing noisy, meaningless diffs and breaking the "reproducible" guarantee).
    prefix = os.path.splitext(os.path.basename(path))[0].lower()[:6]
    for i, cell in enumerate(cells):
        cell["id"] = f"{prefix}-{i:03d}"
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": [], "toc_visible": True},
        "title": title,
    }
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("wrote", path, "(", len(cells), "cells )")


if __name__ == "__main__":
    write_notebook(build_part_a(),
                   os.path.join(OUT_DIR, "PartA_quantum_computing_basics.ipynb"),
                   "PART A: Quantum Computing Basics")
    write_notebook(build_part_b(),
                   os.path.join(OUT_DIR, "PartB_quantum_machine_learning.ipynb"),
                   "PART B: Quantum Machine Learning")
