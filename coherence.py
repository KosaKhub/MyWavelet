import numpy as np
from scipy import ndimage
from numpy.typing import ArrayLike, NDArray
from dataclasses import dataclass
from typing import Union
from .gabor_cwt_general import GaborCwtGeneral

@dataclass
class CachedSignal:
    Wx: NDArray[np.complex128]  # Result of CWT
    Sxx: NDArray[np.float64]    # Result of smoothed power spectrum

class Coherence(GaborCwtGeneral):
    def __init__(self, sample_rate: float, sample_num: int, freqs: ArrayLike, krnl_scale_size_ratio: float = 0.05):
        super().__init__(sample_rate, sample_num, freqs)

        f = self.fftfreqs
        s = self.scales[:, np.newaxis]

        self.smooth_filter_time = np.exp(-2 * (np.pi * s * f) ** 2)

        self.win_len_scale = int(self.scale_num * krnl_scale_size_ratio)
        if self.win_len_scale % 2 == 0:
            self.win_len_scale += 1
        if self.win_len_scale < 1:
            self.win_len_scale = 1
    
    def _smoothing(self, power_spectrum: NDArray) -> NDArray:
        X = np.fft.fft(power_spectrum, axis=-1)
        X_smooth = X * self.smooth_filter_time
        smooth_time = np.fft.ifft(X_smooth, axis=-1).real

        smooth_result = ndimage.uniform_filter1d(
            smooth_time,
            size=self.win_len_scale,
            axis=0,
            mode='constant',
            cval=0.0
        )

        return smooth_result
    
    def _power(self, x: NDArray[np.complex128]) -> NDArray:
        return x.real**2 + x.imag**2
    
    def prepare(self, x: ArrayLike) -> CachedSignal:
        Wx = self.cwt(x)
        Pxx = self._power(Wx)
        Sxx = self._smoothing(Pxx)
        return CachedSignal(Wx=Wx, Sxx=Sxx)

    def calc_coh_phase(self, x: Union[ArrayLike, CachedSignal], y: Union[ArrayLike, CachedSignal], threshold: float = 0.0) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if isinstance(x, CachedSignal):
            Wx, Sxx = x.Wx, x.Sxx
        else:
            Wx = self.cwt(x)
            Pxx = self._power(Wx)
            Sxx = self._smoothing(Pxx)
        
        if isinstance(y, CachedSignal):
            Wy, Syy = y.Wx, y.Sxx
        else:
            Wy = self.cwt(y)
            Pyy = self._power(Wy)
            Syy = self._smoothing(Pyy)
        
        Pxy = Wx * np.conj(Wy)
        Sxy = self._smoothing(Pxy.real) + 1j * self._smoothing(Pxy.imag)

        coh = self._power(Sxy) / (Sxx * Syy + 1e-10)

        mask = (coh >= threshold)
        phase = np.full_like(coh, np.nan)
        phase[mask] = np.angle(Sxy[mask])

        return coh, phase, mask