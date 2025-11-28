import numpy as np
from collections import Counter

class BayesianBiasEngine:
    """
    BAYESIAN UPDATE ENGINE – MACIC BALL 1.0
    ---------------------------------------
    Prior  = hosszú távú gyakoriság
    Likelihood = utolsó N húzás mintája
    Posterior = prior * likelihood  → normalizálva 0..1 közé
    """

    def __init__(self, max_n=90, recent_window=50):
        self.max_n = max_n
        self.recent_window = recent_window

    ############################################################
    # Segéd: normalizálás
    ############################################################
    def _normalize(self, x):
        x = np.array(x, dtype=float)
        mn, mx = x.min(), x.max()
        if mx - mn < 1e-9:
            return np.zeros_like(x)
        return (x - mn) / (mx - mn)

    ############################################################
    # Fő függvény: Bayes posterior
    ############################################################
    def compute(self, all_draws):
        """
        all_draws = [{"date": "...", "numbers": [...]}, ...]
        """
        # Minden szám előfordulása
        flat_all = [n for d in all_draws for n in d["numbers"]]
        freq_all = Counter(flat_all)

        # Utolsó N húzás
        recent = all_draws[-self.recent_window:]
        flat_recent = [n for d in recent for n in d["numbers"]]
        freq_recent = Counter(flat_recent)

        # PRIOR
        prior = np.array([freq_all.get(i, 0) for i in range(1, self.max_n+1)])
        prior = prior / (prior.sum() + 1e-9)

        # LIKELIHOOD
        like = np.array([freq_recent.get(i, 0) for i in range(1, self.max_n+1)])
        like = like / (like.sum() + 1e-9)

        # POSTERIOR
        post = prior * like
        post = post / (post.sum() + 1e-9)

        # Normalizálva tér vissza — 1-indexelt alignment miatt +1 elem
        out = np.zeros(self.max_n+1)
        out[1:] = self._normalize(post)

        return out.tolist()
