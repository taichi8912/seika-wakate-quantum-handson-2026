#!/usr/bin/env python3
"""Build the two hands-on Jupyter notebooks (PART A / PART B) with nbformat.

This generator keeps the notebooks reproducible: the markdown (with LaTeX) and
the validated PennyLane code live here as Python strings, and running this script
re-emits the .ipynb files next to the repo root.

    python tools/build_notebooks.py

Validated against PennyLane 0.42.3 (Colab) and 0.32.0 (QTFPred's pinned version).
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

### このPARTで学ぶこと
- 量子ビットと状態ベクトル、ブロッホ球
- 1量子ビットゲート ($X, H, R_Y, R_Z$) と測定 (Born則)
- 重ね合わせと干渉、量子乱数生成
- テンソル積・2量子ビット・**量子もつれ (Bell状態)**
"""))

    cells.append(md(r"""
## 0. 環境セットアップ

量子計算には **[PennyLane](https://pennylane.ai/)**（Xanadu 社が開発する量子計算・量子機械学習のオープンソースライブラリ）を使います。
PennyLane の特徴は「**量子回路をふつうの Python 関数のように書ける**」ことで、次の2つの概念で動きます。

- **device**: 計算を実行する「量子コンピュータ／シミュレータ」
- **QNode**: 回路（ゲート列＋測定）を関数にしたもの

> 補足: 本ハンズオンで紹介する原著 **QTFPred** は `pennylane==0.32.0` で実装されていますが、ここで使う API
> (`AngleEmbedding`, `StronglyEntanglingLayers`, `RY`, `CNOT`, `expval` など) は最新版まで同じ挙動です。
> Colab で確実に動かすため、検証済みの安定版 `0.42.3` を使用します。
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

    cells.append(code(r"""
# --- small helpers used throughout this notebook ---

def state_after(gates, n_wires=1):
    # Apply a list of 0-argument lambdas to a fresh device and return the state vector.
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
"""))

    cells.append(md(r"""
## 1. PennyLane とは — `device` と `QNode`

PennyLane では量子計算を次の2ステップで書きます。

1. **device**: 計算を実行する「量子コンピュータ／シミュレータ」を指定します。ここでは状態ベクトルを厳密に計算するシミュレータ `default.qubit` を使います。
2. **QNode**: 量子回路を、`@qml.qnode(dev)` を付けた**ただの Python 関数**として書きます。関数を呼ぶと回路が実行され、結果が返ります。

下のセルは「1量子ビットを用意し、$R_Y(\theta)$ で回し、状態ベクトルを返す」最小の例です。
"""))

    cells.append(code(r"""
# A device = a (simulated) quantum computer with 1 qubit
dev = qml.device("default.qubit", wires=1)

# A QNode = a quantum circuit written as a Python function
@qml.qnode(dev)
def my_first_circuit(theta):
    qml.RY(theta, wires=0)   # rotate the qubit by angle theta around the Y axis
    return qml.state()       # return the full state vector

state = my_first_circuit(np.pi / 2)
print("state vector  =", np.round(state, 3))
print("|0> amplitude =", np.round(state[0], 3))
print("|1> amplitude =", np.round(state[1], 3))
"""))

    cells.append(md(r"""
## 2. 量子ビットと状態ベクトル

**古典ビット**は 0 か 1 のどちらかでした。**量子ビット (qubit)** は、その2つの「重ね合わせ」を取れます。

$$|\psi\rangle = \alpha|0\rangle + \beta|1\rangle,\qquad \alpha,\beta\in\mathbb{C},\qquad |\alpha|^2+|\beta|^2=1$$

基底は列ベクトルで表します。

$$|0\rangle=\begin{pmatrix}1\\0\end{pmatrix},\qquad |1\rangle=\begin{pmatrix}0\\1\end{pmatrix}$$

$\alpha,\beta$ を**確率振幅**と呼び、測定すると確率 $|\alpha|^2$ で 0、$|\beta|^2$ で 1 が出ます（次節）。
状態ベクトルはシミュレータが内部に持つ「答え」で、`qml.state()` で覗けます。
"""))

    cells.append(code(r"""
# Prepare |0>, |1>, |+> and look at their state vectors
zero = state_after([])                              # |0>  (do nothing)
one  = state_after([lambda: qml.PauliX(0)])         # X|0> = |1>
plus = state_after([lambda: qml.Hadamard(0)])       # H|0> = |+>

for name, s in [("|0>", zero), ("|1>", one), ("|+>", plus)]:
    probs = np.abs(s) ** 2
    print(f"{name}: state = {np.round(s, 3)},  P(0)={probs[0]:.2f}, P(1)={probs[1]:.2f}")
"""))

    cells.append(md(r"""
## 3. ブロッホ球 — 1量子ビットの状態を「球面上の点」で見る

1量子ビットの純粋状態は、2つの角度 $\theta,\varphi$ で書けて、半径1の球面上の1点に対応します。

$$|\psi\rangle=\cos\frac{\theta}{2}\,|0\rangle+e^{i\varphi}\sin\frac{\theta}{2}\,|1\rangle$$

- 北極 $(\theta=0)$ … $|0\rangle$
- 南極 $(\theta=\pi)$ … $|1\rangle$
- 赤道 $(\theta=\pi/2)$ … $|+\rangle, |-\rangle, \dots$（測定すると 0/1 がランダム）

ゲートとは、この球面上の点を回す操作です。代表的な状態をプロットしてみましょう。
"""))

    cells.append(code(r"""
# Plot several single-qubit states on the Bloch sphere
states = [
    state_after([]),                                               # |0>
    state_after([lambda: qml.PauliX(0)]),                          # |1>
    state_after([lambda: qml.Hadamard(0)]),                        # |+>
    state_after([lambda: qml.Hadamard(0), lambda: qml.PauliZ(0)]), # |->
    state_after([lambda: qml.Hadamard(0), lambda: qml.S(0)]),      # |+i>
]
labels = ["|0>", "|1>", "|+>", "|->", "|+i>"]
plot_bloch_states(states, labels, title="Representative single-qubit states")
"""))

    cells.append(code(r"""
# R_Y(theta) sweeps the state along a meridian from |0> (north pole) toward |1> (south pole)
angles = np.linspace(0, np.pi, 5)
sweep = [state_after([lambda th=th: qml.RY(th, wires=0)]) for th in angles]
sweep_labels = [f"RY({t:.2f})" for t in angles]
plot_bloch_states(sweep, sweep_labels, title="R_Y(theta) rotates |0> toward |1>")
"""))

    cells.append(md(r"""
## 4. 1量子ビットゲート

ゲートは状態ベクトルに掛ける**ユニタリ行列**です。代表的な1量子ビットゲート:

$$X=\begin{pmatrix}0&1\\1&0\end{pmatrix},\qquad
H=\frac{1}{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}$$

$$R_Y(\theta)=\begin{pmatrix}\cos\frac{\theta}{2}&-\sin\frac{\theta}{2}\\[4pt]\sin\frac{\theta}{2}&\cos\frac{\theta}{2}\end{pmatrix},\qquad
R_Z(\phi)=\begin{pmatrix}e^{-i\phi/2}&0\\[2pt]0&e^{i\phi/2}\end{pmatrix}$$

- $X$ は NOT（$|0\rangle\leftrightarrow|1\rangle$）
- $H$ は**重ね合わせを作る**（$H|0\rangle=|+\rangle$）
- $R_Y, R_Z$ は連続パラメータでブロッホ球を回す（後半の量子機械学習で「**学習するゲート**」になります）
"""))

    cells.append(code(r"""
# Apply each gate to |0> and inspect the resulting state + Bloch vector
gate_defs = {
    "X|0>":         [lambda: qml.PauliX(0)],
    "H|0>":         [lambda: qml.Hadamard(0)],
    "RY(pi/3)|0>":  [lambda: qml.RY(np.pi/3, wires=0)],
    "RZ(pi/2)H|0>": [lambda: qml.Hadamard(0), lambda: qml.RZ(np.pi/2, wires=0)],
}
states, labels = [], []
for name, gates in gate_defs.items():
    s = state_after(gates)
    states.append(s); labels.append(name)
    print(f"{name:14s}: {np.round(s, 3)}")
plot_bloch_states(states, labels, title="Action of single-qubit gates on |0>")
"""))

    cells.append(md(r"""
## 5. 測定と Born 則

量子状態は直接は読めません。**測定**すると、状態は基底のどれかに「確率的に」収縮します。

$$|\psi\rangle=\alpha|0\rangle+\beta|1\rangle \ \xrightarrow{\ \text{測定}\ }\
\begin{cases}0 & \text{確率 } |\alpha|^2\\[2pt] 1 & \text{確率 } |\beta|^2\end{cases}$$

これが **Born 則**です。1回の測定では 0/1 のどちらかしか得られないので、量子計算では
「**何度も実行して統計を取る**」ことで確率分布を読み取ります。`shots`（実行回数）を指定してサンプリングしてみましょう。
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
plot_probs(counts, ["0", "1"], title=f"Measuring |+> with {shots} shots (Born rule)")
"""))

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
## 7. 重ね合わせと干渉

$H|0\rangle=|+\rangle$ と $H|1\rangle=|-\rangle$ は、$Z$ 基底（0/1）で測ると**どちらも 50:50** で区別できません。

$$|+\rangle=\tfrac{1}{\sqrt2}(|0\rangle+|1\rangle),\qquad |-\rangle=\tfrac{1}{\sqrt2}(|0\rangle-|1\rangle)$$

違いは**相対位相**（$+$ か $-$）にあります。これを見るには、測定の前にもう一度 $H$ をかけます（＝「$X$ 基底で測る」）。
すると $|+\rangle$ は必ず 0、$|-\rangle$ は必ず 1 になり、**干渉**で位相情報が引き出されます。
これが講義の主張「量子の速さの源は*同時計算*ではなく*干渉*」の最小デモです。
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
## 8. テンソル積と2量子ビット

量子ビットを増やすと、状態空間は**テンソル積**で広がります。2量子ビットなら次元は $2^2=4$:

$$|00\rangle=\begin{pmatrix}1\\0\\0\\0\end{pmatrix},\quad
|01\rangle=\begin{pmatrix}0\\1\\0\\0\end{pmatrix},\quad
|10\rangle=\begin{pmatrix}0\\0\\1\\0\end{pmatrix},\quad
|11\rangle=\begin{pmatrix}0\\0\\0\\1\end{pmatrix}$$

一般に $n$ 量子ビットで次元は $2^n$。**これが「指数的な表現力」の源**であり、同時に古典シミュレーションを難しくする理由です。
2量子ビットゲートの代表が **CNOT**（制御NOT）です。

$$\mathrm{CNOT}=\begin{pmatrix}1&0&0&0\\0&1&0&0\\0&0&0&1\\0&0&1&0\end{pmatrix}$$

制御ビットが 1 のとき、標的ビットを反転します。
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
## 10. まとめ & PART B へ

このPARTで動かしたこと:

- 量子ビット＝**長さ1の複素ベクトル**、ゲート＝それを回す**ユニタリ行列**
- $H$ で**重ね合わせ**、測定で **Born則**の確率、相対位相は**干渉**で引き出せる
- 量子ビットを増やすと次元は $2^n$（**指数的な表現力**）、CNOT で**もつれ**

次の **PART B** では、これらを部品にして「**学習する量子回路**（量子機械学習）」を作り、
最後に講師の原著 **QTFPred**（量子機械学習でゲノムの転写因子結合を予測）の量子回路を実際に動かします。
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
最後に、講師の原著 **QTFPred**（*Briefings in Bioinformatics*, 2025）の量子畳み込み回路を**実装そのままの構成で**動かします。

> **進め方**: 上のセルから順に実行してください。**再起動不要・上から一度で全部動きます**。PART A を未受講でも単体で動きます。

### このPARTで学ぶこと
- 量子回路学習 (QCL) の4ステップ、ニューラルネットとの対応
- データの **Angle encoding**、変分量子回路、期待値測定と勾配学習
- トイデータでの**二値分類**（学習曲線・決定境界）と **data re-uploading**
- **QTFPred の量子畳み込み回路**（4量子ビット, 36パラメータ）を実機構成で再現
"""))

    cells.append(md(r"""
## 0. 環境セットアップ

PART A と同じく **PennyLane** を使います。加えて、機械学習の最適化に **PyTorch**（Colab 標準搭載）、
トイデータ生成に **scikit-learn** を使います。

> 原著 **QTFPred** は `pennylane==0.32.0` + PyTorch で実装されています。本ハンズオンの回路 API
> (`AngleEmbedding`, `StronglyEntanglingLayers`, `qml.qnn.TorchLayer` など) は最新版でも同一に動作するため、
> Colab で確実に動く検証済み安定版 `0.42.3` を使います。
"""))

    cells.append(code(r"""
# PennyLane + scikit-learn (PyTorch & NumPy are pre-installed on Colab)
!pip install -q pennylane==0.42.3 scikit-learn
"""))

    cells.append(code(r"""
import warnings
warnings.filterwarnings("ignore")

%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
import torch
import pennylane as qml
from sklearn.datasets import make_moons
from sklearn.preprocessing import MinMaxScaler

torch.manual_seed(0)
np.random.seed(0)
print("PennyLane:", qml.version(), "| NumPy:", np.__version__, "| PyTorch:", torch.__version__)
"""))

    cells.append(md(r"""
## 1. 量子機械学習と量子回路学習 (QCL)

ニューラルネット (NN) は「パラメータ $W$ を持つ関数 $y=f(Wx+b)$」を、損失 $L(\theta)$ の**勾配降下**で学習します。

$$\theta \leftarrow \theta - \eta\,\nabla_\theta L(\theta)$$

**量子回路学習 (Quantum Circuit Learning, QCL; Mitarai et al. 2018)** は、量子回路を
「パラメータ付きの学習可能な関数」とみなす枠組みで、次の4ステップを回します。

1. **エンコード**: 古典データ $x$ を量子状態 $|\phi(x)\rangle$ にする
2. **変分回路**: 学習するパラメータ $\theta$ を持つユニタリ $U(\theta)$ を作用
3. **測定**: 観測量の期待値を出力 $f(x,\theta)=\langle\phi(x)|U^\dagger(\theta)\,O\,U(\theta)|\phi(x)\rangle$
4. **最適化**: 損失 $L(\theta)$ を古典オプティマイザで最小化 → 2 へ戻る

「**学習するパラメータ＝回転ゲートの角度**」「**層＝ゲートの列**」という対応です。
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
## 2. データエンコーディング — Angle encoding

古典データを量子状態に「載せる」方法は性能を左右します。最も基本的なのが **Angle encoding**：特徴 $x_i\in[0,1]$ を回転角に使います。

$$|\phi(x_i)\rangle=R_Y(\pi x_i)\,|0\rangle=\cos\frac{\pi x_i}{2}\,|0\rangle+\sin\frac{\pi x_i}{2}\,|1\rangle$$

複数の特徴は各量子ビットに載せ、テンソル積で

$$|\psi_{\text{in}}\rangle=\bigotimes_i |\phi(x_i)\rangle$$

となります（$x_i$ は実数の特徴量で、計算基底ケット $|x\rangle$ とは別物です）。QTFPred もこの $R_Y(\pi x)$ による angle encoding を使っています。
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
## 3. 変分量子回路 (Variational Quantum Circuit)

エンコードした状態に、**学習するパラメータ $\theta$ を持つユニタリ $U(\theta)$** を作用させます。
本ハンズオンでは PennyLane の `StronglyEntanglingLayers`（回転ゲート＋CNOT のもつれ層）を使います。これは QTFPred の変分回路と同じ部品です。
最後に量子ビットの $\langle\sigma_z\rangle$（期待値, $[-1,1]$）を読み出します。
"""))

    cells.append(code(r"""
n_qubits = 2
dev = qml.device("default.qubit", wires=n_qubits)

@qml.qnode(dev)
def vqc(x, weights):
    qml.AngleEmbedding(np.pi * x, wires=range(n_qubits), rotation="Y")  # encode
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))        # variational U(theta)
    return qml.expval(qml.PauliZ(0))                                    # measure <Z> on qubit 0

shape = (2, n_qubits, 3)                          # (n_layers, n_wires, 3)
init_w = np.random.uniform(0, 2*np.pi, shape)
x_demo = np.array([0.3, 0.8])
print("output <Z> for x =", x_demo, "->", round(float(vqc(x_demo, init_w)), 4))
print("number of trainable parameters:", init_w.size)

fig, ax = qml.draw_mpl(vqc)(x_demo, init_w)
ax.set_title("Variational circuit: AngleEmbedding + StronglyEntanglingLayers")
plt.show()
"""))

    cells.append(md(r"""
## 4. 期待値測定と勾配学習

回路の出力は期待値 $f(x,\theta)=\langle\sigma_z\rangle\in[-1,1]$ という**滑らかな関数**です。
だから損失 $L(\theta)$ を $\theta$ で微分でき、勾配降下で学習できます
（量子回路の勾配は「パラメータシフト則」で厳密に計算できますが、本ハンズオンでは PennyLane / PyTorch に自動でやってもらいます）。
実際に「出力」と「その勾配」を計算してみましょう。最も簡単な例 $f(\theta)=\langle Z\rangle=\cos\theta$ では、勾配は $-\sin\theta$ になるはずです。
"""))

    cells.append(code(r"""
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
## 5. トイ二値分類 — 量子回路で「学習」する

2次元の特徴を持つ2クラスデータ（`make_moons`）を、量子回路で分類します。流れは QCL そのものです。

1. 各サンプル $x=(x_1,x_2)$ を angle encoding
2. `StronglyEntanglingLayers` の変分回路 $U(\theta)$
3. $\langle\sigma_z\rangle$ を出力 → ロジットに変換
4. 交差エントロピー損失を PyTorch の Adam で最小化

学習曲線（損失・精度）と決定境界を見てみましょう。
"""))

    cells.append(code(r"""
# --- data ---
X, y = make_moons(n_samples=200, noise=0.15, random_state=0)
X = MinMaxScaler().fit_transform(X)            # scale features into [0,1] for angle encoding
Xt = torch.tensor(X, dtype=torch.float32)
yt = torch.tensor(y, dtype=torch.float32)

# --- quantum model wrapped as a torch layer ---
n_qubits = 2
dev = qml.device("default.qubit", wires=n_qubits)
def circuit(inputs, weights):
    qml.AngleEmbedding(inputs * np.pi, wires=range(n_qubits), rotation="Y")
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    return qml.expval(qml.PauliZ(0))
qnode = qml.QNode(circuit, dev, interface="torch")
n_layers = 3
model = qml.qnn.TorchLayer(qnode, {"weights": (n_layers, n_qubits, 3)})

opt = torch.optim.Adam(model.parameters(), lr=0.1)
loss_fn = torch.nn.BCEWithLogitsLoss()
n_epochs = 40
hist_loss, hist_acc = [], []
for epoch in range(n_epochs):
    opt.zero_grad()
    logits = model(Xt).reshape(-1) * 3.0       # scale <Z> in [-1,1] into a logit range
    loss = loss_fn(logits, yt)
    loss.backward(); opt.step()
    with torch.no_grad():
        acc = ((torch.sigmoid(logits) > 0.5).float() == yt).float().mean().item()
    hist_loss.append(loss.item()); hist_acc.append(acc)
print(f"final: loss = {hist_loss[-1]:.3f}, train accuracy = {hist_acc[-1]:.3f}")

# --- learning curves ---
fig, ax1 = plt.subplots(figsize=(6, 3.6))
ax1.plot(hist_loss, color="#4472C4", label="loss")
ax1.set_xlabel("epoch"); ax1.set_ylabel("BCE loss", color="#4472C4")
ax2 = ax1.twinx(); ax2.plot(hist_acc, color="#28A745", label="accuracy")
ax2.set_ylabel("train accuracy", color="#28A745"); ax2.set_ylim(0, 1.02)
lines = ax1.get_lines() + ax2.get_lines()
ax1.legend(lines, [ln.get_label() for ln in lines], loc="center right")
ax1.set_title("Learning curve of the quantum classifier")
plt.tight_layout(); plt.show()
"""))

    cells.append(code(r"""
# --- decision boundary ---
xx, yy = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 60))
grid = np.c_[xx.ravel(), yy.ravel()]
with torch.no_grad():
    zz = torch.sigmoid(model(torch.tensor(grid, dtype=torch.float32)).reshape(-1) * 3.0).numpy()
zz = zz.reshape(xx.shape)

fig, ax = plt.subplots(figsize=(5.4, 4.4))
cf = ax.contourf(xx, yy, zz, levels=20, cmap="coolwarm", alpha=0.75)
ax.scatter(X[y == 0, 0], X[y == 0, 1], c="#1f4e79", edgecolor="white", label="class 0", s=25)
ax.scatter(X[y == 1, 0], X[y == 1, 1], c="#b22222", edgecolor="white", label="class 1", s=25)
plt.colorbar(cf, ax=ax, label="P(class 1)")
ax.set_xlabel("feature x1"); ax.set_ylabel("feature x2")
ax.set_title("Decision boundary learned by the quantum circuit"); ax.legend()
plt.tight_layout(); plt.show()
"""))

    cells.append(md(r"""
## 6. Data re-uploading — 表現力を上げる

エンコードを**1回だけ**でなく、変分層の間に**繰り返し**データを入れ直すと、量子回路が表現できる関数のクラスが広がり、
複雑な境界を学べるようになります（**data re-uploading**）。QTFPred も `AngleEmbedding` を（初回エンコードを含め）**計3回**入れる構成です（次節）。
ここでは「再アップロードあり／なし」を同条件で学習し、テスト精度を比べます（初期値による偶然を避けるため、複数シードの平均で比較します）。
"""))

    cells.append(code(r"""
from sklearn.model_selection import train_test_split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=1)
Xtr_t = torch.tensor(Xtr, dtype=torch.float32); ytr_t = torch.tensor(ytr, dtype=torch.float32)
Xte_t = torch.tensor(Xte, dtype=torch.float32); yte_t = torch.tensor(yte, dtype=torch.float32)

def make_model(reupload):
    dev = qml.device("default.qubit", wires=2)
    def circ(inputs, weights):
        for layer in range(weights.shape[0]):
            if layer == 0 or reupload:
                qml.AngleEmbedding(inputs * np.pi, wires=range(2), rotation="Y")
            qml.StronglyEntanglingLayers(weights[layer:layer+1], wires=range(2))
        return qml.expval(qml.PauliZ(0))
    qn = qml.QNode(circ, dev, interface="torch")
    return qml.qnn.TorchLayer(qn, {"weights": (3, 2, 3)})

def train(model, epochs=40):
    opt = torch.optim.Adam(model.parameters(), lr=0.1); lf = torch.nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        opt.zero_grad(); loss = lf(model(Xtr_t).reshape(-1) * 3.0, ytr_t); loss.backward(); opt.step()
    with torch.no_grad():
        acc = ((torch.sigmoid(model(Xte_t).reshape(-1) * 3.0) > 0.5).float() == yte_t).float().mean().item()
    return acc

def run_seed(seed, reupload):
    torch.manual_seed(seed)
    return train(make_model(reupload))

seeds = [0, 1, 2]
acc_no  = float(np.mean([run_seed(s, False) for s in seeds]))
acc_yes = float(np.mean([run_seed(s, True)  for s in seeds]))
print(f"mean test accuracy over {len(seeds)} seeds  WITHOUT re-uploading: {acc_no:.3f}")
print(f"mean test accuracy over {len(seeds)} seeds  WITH    re-uploading: {acc_yes:.3f}")

fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.bar(["no re-upload", "re-upload"], [acc_no, acc_yes], color=["#9bb7d4", "#4472C4"])
ax.set_ylim(0, 1.05); ax.set_ylabel("mean test accuracy")
ax.set_title("Effect of data re-uploading (mean over 3 seeds)")
for i, a in enumerate([acc_no, acc_yes]):
    ax.text(i, a + 0.02, f"{a:.2f}", ha="center")
plt.tight_layout(); plt.show()
"""))

    cells.append(md(r"""
## 7. QTFPred の量子畳み込み回路を動かす

ここまでの部品を組み合わせると、講師の原著 **QTFPred**
（*Briefings in Bioinformatics*, 2025; [GitHub](https://github.com/taichi8912/QTFPred)）の量子回路にたどり着きます。

QTFPred は DNA 配列上で TF（転写因子）の結合を**塩基解像度**で予測するモデルで、その心臓部が **1次元 量子畳み込み (quantum convolution)** です。
畳み込みフィルタを量子回路にした、と考えてください。手順は3ステップ:

- **① Encoding**: DNA 由来の特徴 $x_i$ を $R_Y(\pi x_i)$ で 4 量子ビットに angle encoding
- **② Unitary processing**: パラメータ付きユニタリ $U(\theta)$（`StronglyEntanglingLayers` ×2 ＋ データ再アップロード ＋ 最終 `Rot` 層、計 **36 パラメータ**）
- **③ Measurement**: 各量子ビットの $\langle\sigma_z\rangle$（4つの実数）を取り出して古典特徴に戻す

$$f_i(\theta)=\langle\psi_{\text{out}}|\,\sigma_z^{(i)}\,|\psi_{\text{out}}\rangle,\qquad |\psi_{\text{out}}\rangle=U(\theta)\,|\psi_{\text{in}}\rangle$$

**Kernel Division Strategy**: 受容野 16 bp をそのまま量子化すると $2^{16}=65536$ 次元でメモリが爆発します。
そこで QTFPred は「**4量子ビットの量子畳み込み（4 bp）＋ 13 bp の古典畳み込み**」に分割して、この問題を回避しています。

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
print("QTFPred quantum-conv trainable parameters:", sum(p.numel() for p in qconv.parameters()))
print("output for demo input:", [round(float(v), 3) for v in qconv(torch.tensor(demo_x, dtype=torch.float32))])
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
## 8. なぜ少データで頑健なのか（仮説）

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

    cells.append(md(r"""
## 9. クロージング

お疲れさまでした！ PART A の「重ね合わせ・もつれ・測定」から、PART B の「学習する量子回路」、
そして実研究 **QTFPred** までを手で動かしました。

**一本道のまとめ**: 量子（重ね合わせ・もつれ）→ 量子計算（ユニタリ＋測定）→ 量子機械学習（QCL）→ 生命科学応用（QTFPred）。
量子は魔法ではなく、線形代数で書ける道具です。使いどころを見極めれば、生命科学を前に進められます。

### もっと学ぶ（解説ブログ・LeapLeaper）
- [転写因子結合解析のための量子機械学習フレームワーク QTFPred — 著者解説](https://www.leapleaper.jp/2025/12/18/quantum-ml-framework4transcription-factor-binding-analysis/)
- [量子コンピューターとAI: ニューラルネットワークやLLMとの関係](https://www.leapleaper.jp/2023/08/03/quantum-computiing-and-ai/)
- [量子テレポーテーションを回路図と計算式で確認してみよう](https://www.leapleaper.jp/2023/05/25/check-quantum-teleportation-with-circuit-diagram-and-formulas/)
- [AlphaQubit: 人工知能が加速する量子コンピューター実現への道](https://www.leapleaper.jp/2025/01/09/alphaqubit-ai-accelerates-the-road2quantum-computing/)

### 引用 (QTFPred)
> Matsubara, T., *et al.* "QTFPred: robust high-performance quantum machine learning modeling that predicts main and cooperative transcription factor bindings with base resolution." *Briefings in Bioinformatics*, 26(6):bbaf604, 2025. DOI: [10.1093/bib/bbaf604](https://doi.org/10.1093/bib/bbaf604)
""" + LINKS_FOOTER))

    return cells


def write_notebook(cells, path, title):
    nb = nbf.v4.new_notebook()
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
