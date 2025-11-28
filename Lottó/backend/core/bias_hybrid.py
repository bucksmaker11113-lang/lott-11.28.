# FILE: core/bias_hybrid.py
# Hybrid Bias Engine – Macic Ball 1.0

import numpy as np

class HybridBiasEngine:
    def __init__(self,
                 w_single=0.25,
                 w_pair=0.15,
                 w_trio=0.15,
                 w_entropy=0.10,
                 w_wavelet=0.10,
                 w_fft=0.10,
                 w_stability=0.15):

        self.w_single = w_single
        self.w_pair = w_pair
        self.w_trio = w_trio
        self.w_entropy = w_entropy
        self.w_wavelet = w_wavelet
        self.w_fft = w_fft
        self.w_stability = w_stability

    def _normalize(self, x):
        x = np.array(x, dtype=float)
        mn, mx = np.min(x), np.max(x)
        if mx - mn < 1e-9:
            return np.zeros_like(x)
        return (x - mn) / (mx - mn)

    def _stability_score(self, F):
        mean = F.mean(axis=1)
        std  = F.std(axis=1) + 1e-9
        z = (mean - mean.mean()) / std
        return self._normalize(z)

    def compute(self, F):
        single = F[:, 0]
        pair   = F[:, 1]
        trio   = F[:, 2]
        entr   = F[:, -3]
        wave   = F[:, -2]
        fft    = F[:, -1]

        stability = self._stability_score(F)

        hybrid = (
            self.w_single   * self._normalize(single) +
            self.w_pair     * self._normalize(pair)   +
            self.w_trio     * self._normalize(trio)   +
            self.w_entropy  * self._normalize(entr)   +
            self.w_wavelet  * self._normalize(wave)   +
            self.w_fft      * self._normalize(fft)    +
            self.w_stability* stability
        )

        return self._normalize(hybrid).tolist()