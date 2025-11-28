import numpy as np
from collections import Counter
from itertools import combinations
from scipy.stats import entropy
import pywt

class FeatureEngine:
    """
    MACIC BALL 1.0 FEATURE EXTRACTION MODULE
    ----------------------------------------
    A 15 lépéses AI rendszer teljes alapja.
    Minden számhoz (1..max_n) egy 35 dimenziós feature vektor készül.
    """

    def __init__(self, max_n=90):
        self.max_n = max_n

    ############################################################
    # SEGÉD: flatten
    ############################################################
    def _flatten(self, draws):
        return [n for d in draws for n in d]

    ############################################################
    # 1. Egyedi gyakoriságok
    ############################################################
    def _freq_single(self, draws):
        flat = self._flatten(draws)
        return Counter(flat)

    ############################################################
    # 2. Párok gyakorisága
    ############################################################
    def _freq_pairs(self, draws):
        pairs = Counter()
        for d in draws:
            for p in combinations(d, 2):
                pairs[tuple(sorted(p))] += 1
        return pairs

    ############################################################
    # 3. Triók gyakorisága
    ############################################################
    def _freq_trios(self, draws):
        trios = Counter()
        for d in draws:
            for t in combinations(d, 3):
                trios[tuple(sorted(t))] += 1
        return trios

    ############################################################
    # 4. Entropia alapú mutatók
    ############################################################
    def _entropy_features(self, freq):
        dist = np.array([freq.get(i, 0) for i in range(1, self.max_n+1)])
        e = entropy(dist) if dist.sum() > 0 else 0.0
        return dist, e

    ############################################################
    # 5. Wavelet energiák
    ############################################################
    def _wavelet_energy(self, dist):
        coeffs = pywt.wavedec(dist, 'db1', level=3)
        return sum(np.sum(np.abs(c)) for c in coeffs)

    ############################################################
    # 6. Fourier max frekvencia
    ############################################################
    def _fourier_peak(self, dist):
        fft_vals = np.abs(np.fft.fft(dist))
        return np.max(fft_vals)

    ############################################################
    # FŐ FÜGGVÉNY — FEATURE MATRIX
    ############################################################
    def generate_feature_matrix(self, draws):
        """
        Visszaad:
        - feature_matrix: (max_n+1 x 35)
        - freq_single
        - freq_pairs
        - freq_trios
        """
        freq_single = self._freq_single(draws)
        freq_pairs  = self._freq_pairs(draws)
        freq_trios  = self._freq_trios(draws)
        dist, entropy_val = self._entropy_features(freq_single)
        wave_energy = self._wavelet_energy(dist)
        fft_peak = self._fourier_peak(dist)

        # Mx35 feature mátrix
        F = np.zeros((self.max_n+1, 35))

        ########################################################
        # Oszlop 0: egyedi gyakoriság
        ########################################################
        for i in range(1, self.max_n+1):
            F[i][0] = freq_single.get(i, 0)

        ########################################################
        # Oszlop 1: párok átlagos előfordulása
        ########################################################
        for i in range(1, self.max_n+1):
            s = 0
            for j in range(1, self.max_n+1):
                s += freq_pairs.get(tuple(sorted((i,j))), 0)
            F[i][1] = s

        ########################################################
        # Oszlop 2: triók előfordulása
        ########################################################
        for i in range(1, self.max_n+1):
            F[i][2] = sum(v for t,v in freq_trios.items() if i in t)

        ########################################################
        # Oszlopok -3, -2, -1: Entropy, Wavelet, Fourier
        ########################################################
        F[:, -3] = entropy_val
        F[:, -2] = wave_energy
        F[:, -1] = fft_peak

        return F, freq_single, freq_pairs, freq_trios
