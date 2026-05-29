# MyWavelet

ガボールウェーブレットを用いた連続ウェーブレット変換（CWT）およびウェーブレットコヒーレンス解析のPythonライブラリです。

## 機能

- **GaborCwt** : 対数スケールで周波数を自動生成するCWT
- **GaborCwtGeneral** : 任意の周波数配列を指定できる汎用CWT
- **Coherence** : 2信号間のウェーブレットコヒーレンスと位相差の計算

## 依存ライブラリ

- numpy
- scipy

## インストール

```bash
git clone https://github.com/KosaKhub/MyWavelet.git
```

## 使い方

### GaborCwtGeneral（汎用CWT）

```python
import numpy as np
from MyWavelet.gabor_cwt_general import GaborCwtGeneral

sample_rate = 1000  # Hz
sample_num = 1024
freqs = np.linspace(1, 100, 50)  # 解析する周波数 [Hz]

cwt = GaborCwtGeneral(sample_rate, sample_num, freqs)

x = np.random.randn(sample_num)
Wx = cwt.cwt(x)          # shape: (周波数数, サンプル数)
x_rec = cwt.icwt(Wx, return_real=True)  # 逆変換
```

### GaborCwt（対数スケールCWT）

```python
from MyWavelet.gabor_cwt import GaborCwt

# base_freq × resolution^i (i=0,1,...,scale_num-1) の周波数を自動生成
cwt = GaborCwt(
    sample_rate=1000,
    sample_num=1024,
    scale_num=50,
    base_freq=1.0,
    resolution=1.1
)

Wx = cwt.cwt(x)
x_rec = cwt.icwt(Wx)
```

### Coherence（ウェーブレットコヒーレンス）

```python
from MyWavelet.coherence import Coherence

coh_analyzer = Coherence(sample_rate=1000, sample_num=1024, freqs=freqs)

# 2信号のコヒーレンスと位相差を計算
coh, phase, mask = coh_analyzer.calc_coh_phase(x, y, threshold=0.5)
# coh  : コヒーレンス (0〜1)、shape: (周波数数, サンプル数)
# phase: 位相差 [rad]、コヒーレンスがthreshold未満の点はNaN
# mask : コヒーレンスがthreshold以上の点のブールマスク
```

#### CachedSignal を使った高速化

同じ信号を複数回比較する場合、CWT結果をキャッシュして再利用できます。

```python
cached_x = coh_analyzer.prepare(x)
coh_xy, phase_xy, _ = coh_analyzer.calc_coh_phase(cached_x, y)
coh_xz, phase_xz, _ = coh_analyzer.calc_coh_phase(cached_x, z)
```

## クラス一覧

### `GaborCwtGeneral(sample_rate, sample_num, freqs)`

| パラメータ | 型 | 説明 |
|---|---|---|
| `sample_rate` | float | サンプリングレート [Hz] |
| `sample_num` | int | サンプル数 |
| `freqs` | array-like | 解析する周波数の配列 [Hz] |

| メソッド | 説明 |
|---|---|
| `cwt(x)` | CWTを計算し、複素スペクトログラムを返す |
| `icwt(Wx, return_real)` | 逆CWTで信号を再構成する |

### `GaborCwt(sample_rate, sample_num, scale_num, base_freq, resolution)`

`GaborCwtGeneral` と同じインターフェース。周波数を `base_freq × resolution^i` で自動生成。

### `Coherence(sample_rate, sample_num, freqs, krnl_scale_size_ratio)`

`GaborCwtGeneral` を継承。

| パラメータ | 型 | 説明 |
|---|---|---|
| `krnl_scale_size_ratio` | float | スケール方向の平滑化カーネルサイズ（スケール数に対する比率、デフォルト: 0.05） |

| メソッド | 説明 |
|---|---|
| `prepare(x)` | CWTと平滑化パワーを事前計算してキャッシュする |
| `calc_coh_phase(x, y, threshold)` | コヒーレンスと位相差を計算する |

## ライセンス

MIT License
