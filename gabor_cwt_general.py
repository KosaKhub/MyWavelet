import numpy as np
from numpy.typing import ArrayLike, NDArray

class GaborCwtGeneral:
    def __init__(self, sample_rate: float, sample_num: int, freqs: ArrayLike):
        self.sample_rate = sample_rate
        self.sample_num = sample_num
        self.freqs = np.array(freqs)

        self.scale_num = self.freqs.shape[0]
        self.dt = 1/self.sample_rate
        self.scales = self.freq2scale(self.freqs)

        self.fftfreqs = np.fft.fftfreq(self.sample_num, d=self.dt)

        w = 2 * np.pi * self.fftfreqs
        self.psi_hat = self.gabor_hat(self.scales[:, np.newaxis], w)

        self.C = self._get_C(wmax=100)
        df: NDArray = np.gradient(self.freqs)
        self.weights = (df / self.freqs)[:, np.newaxis]
    
    def freq2scale(self, f): return 1/f
    def gabor(self, a, t): return 1/(a*np.pi**0.25) * np.exp(-t**2/(2*a**2)) * np.exp(1j*2*np.pi/a*t)
    def gabor_hat(self, a, w): return np.sqrt(2)*np.pi**0.25 * np.exp(-(a*w - 2*np.pi)**2/2)

    def _get_C(self, wmax=1000) -> float:
        dw = 0.01
        w = np.arange(-wmax, wmax, dw)
        C = dw * np.sum(self.gabor_hat(1, w)**2/np.abs(w))
        return C
    
    def cwt(self, x: ArrayLike) -> NDArray[np.complex128]:
        x_hat = np.fft.fft(x)
        cwt_result = np.fft.ifft(x_hat * self.psi_hat)
        return cwt_result
    
    def icwt(self, cwt_result: NDArray[np.complex128], return_real: bool = False) -> NDArray:
        cwt_hat = np.fft.fft(cwt_result)
        conv = np.fft.ifft(cwt_hat * self.psi_hat)
        reconstructed: NDArray = 2 / self.C * np.sum(conv * self.weights, axis=0)
        
        if return_real:
            return reconstructed.real
        return reconstructed