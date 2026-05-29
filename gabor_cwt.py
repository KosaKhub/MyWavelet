import numpy as np

class GaborCwt:
    def __init__(self, sample_rate, sample_num, scale_num, base_freq, resolution):
        self.sample_rate = sample_rate
        self.sample_num = sample_num
        self.scale_num = scale_num
        self.base_freq = base_freq
        self.resolution = resolution
        self.dt = 1/self.sample_rate
        self.scale_index = np.arange(0, self.scale_num)
        self.freqs = self.base_freq * self.resolution ** self.scale_index
        self.scales = self.freq2scale(self.freqs)
        self.fftfreqs = np.fft.fftfreq(self.sample_num, d=self.dt)
        self.psi_hat = np.array([self.gabor_hat(scale, 2*np.pi*self.fftfreqs) for scale in self.scales], dtype=complex)
        self.C = self._get_C(wmax=100)
    
    def freq2scale(self, f):
        return 1/f
    
    def gabor(self, a, t):
        return 1/(a*np.pi**0.25) * np.exp(-t**2/(2*a**2)) * np.exp(1j*2*np.pi/a*t)
    
    def gabor_hat(self, a, w):
        return np.sqrt(2)*np.pi**0.25 * np.exp(-(a*w - 2*np.pi)**2/2)
    
    def _get_C(self, wmax=1000):
        dw = 0.01
        w = np.arange(-wmax, wmax, dw)
        C = dw * np.sum(self.gabor_hat(1, w)**2/np.abs(w))
        return C
    
    def cwt(self, x):
        x_hat = np.array([np.fft.fft(x)] * self.scale_num, dtype=complex)
        cwt_result = np.fft.ifft(x_hat * self.psi_hat)

        return cwt_result
    
    def icwt(self, cwt_result):
        cwt_hat = np.fft.fft(cwt_result)
        conv = np.fft.ifft(cwt_hat * self.psi_hat)

        return 2*np.log(self.resolution)/self.C * np.sum(conv, axis=0)
