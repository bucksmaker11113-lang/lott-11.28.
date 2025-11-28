import os

files = {

# =========================
# core/loader.py
# =========================
"core/loader.py": r"""
import pandas as pd

class GameLoader:
    def load_otos(self):
        return self._load("data/otos.xls", 5)

    def load_hatos(self):
        return self._load("data/hatos.xls", 6)

    def load_skandi(self):
        # gépi + kézi húzás egyben kezelve
        return self._load("data/skandi.xls", 7)

    def load_joker(self):
        return self._load("data/joker.xls", 6, joker=True)

    def _load(self, path, count, joker=False):
        try:
            df = pd.read_excel(path)
        except:
            return []

        draws = []
        for idx,row in df.iterrows():
            nums = []
            if joker:
                # Joker 6 jegy — külön oszlopok
                for c in ["B","C","D","E","F","G"]:
                    if c in df.columns:
                        nums.append(int(row[c]))
            else:
                # sima lottók
                cols = df.columns[1:1+count]
                for c in cols:
                    nums.append(int(row[c]))

            draws.append({
                "date": str(row[df.columns[0]]),
                "numbers": nums
            })
        return draws
""",

# =========================
# core/feature_engine.py
# =========================
"core/feature_engine.py": r"""
import numpy as np

class FeatureEngine:
    def compute(self, draws):
        if not draws:
            return {}

        freq = {}
        for d in draws:
            for n in d["numbers"]:
                freq[n] = freq.get(n, 0) + 1

        total = sum(freq.values()) if freq else 1
        norm = {k: v / total for k,v in freq.items()}

        return {
            "freq": freq,
            "norm": norm
        }
""",

# =========================
# core/bias_hybrid.py
# =========================
"core/bias_hybrid.py": r"""
import numpy as np

class HybridBiasEngine:
    def compute(self, draws):
        freq = {}
        recent = {}

        if not draws:
            return [0]*100

        lastN = draws[-20:]
        for d in draws:
            for n in d["numbers"]:
                freq[n] = freq.get(n,0)+1

        for d in lastN:
            for n in d["numbers"]:
                recent[n] = recent.get(n,0)+1

        out = [0]*100
        for i in range(1,100):
            f = freq.get(i,0)
            r = recent.get(i,0)
            out[i] = 0.7*f + 0.3*r

        mx = max(out)
        if mx>0:
            out = [x/mx for x in out]

        return out
""",

# =========================
# core/bias_bayes.py
# =========================
"core/bias_bayes.py": r"""
import numpy as np

class BayesBiasEngine:
    def compute(self, draws):
        if not draws:
            return [0]*100

        freq = {}
        for d in draws:
            for n in d["numbers"]:
                freq[n] = freq.get(n,0)+1

        total = sum(freq.values()) if freq else 1
        prior = {k: v/total for k,v in freq.items()}

        recent = draws[-20:]
        recent_f = {}
        for d in recent:
            for n in d["numbers"]:
                recent_f[n] = recent_f.get(n,0)+1

        out = [0]*100
        for i in range(1,100):
            pr = prior.get(i,0)
            lk = recent_f.get(i,0) / (len(recent)*7+1e-9)
            post = pr * lk
            out[i] = post

        mx = max(out)
        if mx>0:
            out = [x/mx for x in out]
        return out
""",

# =========================
# core/bias_markov.py
# =========================
"core/bias_markov.py": r"""
import numpy as np

class MarkovBiasEngine:
    def compute(self, draws):
        if len(draws)<2:
            return [0]*100

        trans = {}
        for i in range(1,100):
            trans[i] = {}

        for i in range(len(draws)-1):
            prev = draws[i]["numbers"]
            nxt  = draws[i+1]["numbers"]
            for a in prev:
                for b in nxt:
                    trans[a][b] = trans[a].get(b,0)+1

        out = [0]*100
        for i in range(1,100):
            if trans[i]:
                out[i] = sum(trans[i].values())
        mx=max(out)
        if mx>0:
            out=[x/mx for x in out]
        return out
""",

# =========================
# core/penalty_population.py
# =========================
"core/penalty_population.py": r"""
class PopulationPenaltyEngine:
    def compute(self, draws):
        # büntetés: dátumszámok (1–31) népszerűek
        out=[0]*100
        if not draws:
            return out

        pop={}
        for d in draws:
            for n in d["numbers"]:
                pop[n]=pop.get(n,0)+1

        mx = max(pop.values()) if pop else 1
        for i,v in pop.items():
            if i<=31:
                out[i]=v/mx
        return out
""",

# =========================
# core/bias_entropy.py
# =========================
"core/bias_entropy.py": r"""
import numpy as np
import math

class EntropyBiasEngine:
    def compute(self, draws):
        out=[0]*100
        if not draws:
            return out
        freq={}
        for d in draws:
            for n in d["numbers"]:
                freq[n]=freq.get(n,0)+1

        total=sum(freq.values()) if freq else 1
        ent=0
        for k,v in freq.items():
            p=v/total
            ent+=-p*math.log(p+1e-9)

        for i in range(1,100):
            out[i]=ent/(math.log(100))

        return out
""",

# =========================
# core/bias_wavelet.py
# =========================
"core/bias_wavelet.py": r"""
class WaveletBiasEngine:
    def compute(self, draws):
        # dummy hullám-próba
        out=[0]*100
        if not draws:
            return out
        for d in draws[-50:]:
            for n in d["numbers"]:
                out[n]+=1
        mx=max(out)
        if mx>0:
            out=[x/mx for x in out]
        return out
""",

# =========================
# core/copula_engine.py
# =========================
"core/copula_engine.py": r"""
import numpy as np

class CopulaEngine:
    def compute(self, draws):
        out=[0]*100
        if not draws:
            return out
        pairs={}
        for d in draws:
            nums=d["numbers"]
            for i in nums:
                for j in nums:
                    if i!=j:
                        pairs[(i,j)]=pairs.get((i,j),0)+1

        score=[0]*100
        for (i,j),v in pairs.items():
            score[i]+=v
            score[j]+=v

        mx=max(score)
        if mx>0:
            score=[x/mx for x in score]
        return score
""",

# =========================
# core/filters.py
# =========================
"core/filters.py": r"""
class Filters:
    def filter(self, combo, game_type, past_big_hits, past_hits_by_level, pop_table):
        # sum limit
        s=sum(combo)
        if s<10 or s>300:
            return False

        # no full sequences
        seq=0
        for i in range(len(combo)-1):
            if combo[i]+1==combo[i+1]:
                seq+=1
        if seq>=3:
            return False

        # no old big wins
        for h in past_big_hits:
            if len(set(combo).intersection(h))>=4:
                return False

        return True

    def joker_match_exclusion(self, num, past_joker):
        # jobbról-balra egyezés tiltása 4+
        for old in past_joker:
            eq=0
            for i in range(1,7):
                if num[-i]==old[-i]:
                    eq+=1
                else:
                    break
            if eq>=4:
                return True
        return False
""",

}  # end of core map
# =========================
# ml/xgb_model.py
# =========================
files["ml/xgb_model.py"] = r"""
import numpy as np

class XGBModel:
    def __init__(self):
        pass

    def predict(self, features):
        # Demo (helyére XGBoost kerülhet)
        out = [0]*100
        freq = features.get("norm", {})
        for k,v in freq.items():
            out[k] = v
        mx = max(out)
        if mx>0:
            out=[x/mx for x in out]
        return out
"""

# =========================
# ml/dnn_model.py
# =========================
files["ml/dnn_model.py"] = r"""
import numpy as np

class DNNModel:
    def __init__(self):
        pass

    def predict(self, features):
        # Dummy nonlinear mix
        out=[0]*100
        freq = features.get("freq", {})
        for k,v in freq.items():
            out[k] = np.tanh(v/10)
        mx=max(out)
        if mx>0:
            out=[x/mx for x in out]
        return out
"""

# =========================
# ml/lstm_model.py
# =========================
files["ml/lstm_model.py"] = r"""
import numpy as np

class LSTMModel:
    def __init__(self):
        pass

    def predict(self, draws):
        out=[0]*100
        if not draws:
            return out
        seq = {}
        for d in draws[-50:]:
            for n in d["numbers"]:
                seq[n]=seq.get(n,0)+1
        mx=max(seq.values()) if seq else 1
        for i,v in seq.items():
            out[i]=v/mx
        return out
"""

# =========================
# ml/trainer.py
# =========================
files["ml/trainer.py"] = r"""
class MLTrainer:
    def __init__(self, xgb, dnn, lstm):
        self.xgb = xgb
        self.dnn = dnn
        self.lstm = lstm

    def train(self, draws):
        # jelenlegi dummy implementáció (helyére kerülhet valós)
        return True
"""
# =========================
# optimizers/rl_optimizer.py
# =========================
files["optimizers/rl_optimizer.py"] = r"""
import numpy as np
import random

class RLOptimizer:
    def __init__(self, weight_count=10):
        self.weight_count = weight_count
        self.weights = np.ones(weight_count) / weight_count
        self.lr = 0.05

    def reward(self, combos, past_hits):
        score = 0
        for c in combos:
            for prev in past_hits:
                overlap = len(set(c).intersection(prev))
                score -= overlap
        return score

    def update(self, generated_combos, past_hits):
        r = self.reward(generated_combos, past_hits)
        noise = np.random.normal(0, 0.1, size=self.weight_count)
        self.weights += self.lr * (r * noise)
        self.weights = np.maximum(self.weights, 0)
        if self.weights.sum() > 0:
            self.weights /= self.weights.sum()
        return self.weights
"""
# =========================
# optimizers/genetic_optimizer.py
# =========================
files["optimizers/genetic_optimizer.py"] = r"""
import random

class GeneticOptimizer:
    def __init__(self, pop_size=200, mutation_rate=0.1):
        self.pop_size = pop_size
        self.mutation_rate = mutation_rate

    def mutate(self, combo, max_n):
        if random.random() < self.mutation_rate:
            idx = random.randint(0, len(combo)-1)
            combo[idx] = random.randint(1, max_n)
        return sorted(set(combo))

    def crossover(self, a, b):
        cut = len(a)//2
        child = sorted(set(a[:cut] + b[cut:]))
        return child

    def evolve(self, combos, max_n):
        next_gen = []
        for _ in range(self.pop_size):
            p1 = random.choice(combos)
            p2 = random.choice(combos)
            c = self.crossover(p1, p2)
            c = self.mutate(c, max_n)
            if len(c) == len(p1):
                next_gen.append(c)
        return next_gen
"""
# =========================
# fusion/masterbias.py
# =========================
files["fusion/masterbias.py"] = r"""
import numpy as np

class MasterBiasFusion:
    def __init__(self, weights=None):
        if weights is None:
            self.weights = np.array([
                0.15,  # hybrid
                0.10,  # bayes
                0.10,  # markov
                0.10,  # copula
                0.05,  # entropy
                0.05,  # wavelet
                0.10,  # population penalty (negative)
                0.10,  # xgb
                0.10,  # dnn
                0.15   # lstm
            ])
        else:
            self.weights = np.array(weights)

    def _normalize(self, x):
        x = np.array(x)
        x = x - x.min()
        if x.max() > 0:
            x = x / x.max()
        return x

    def fuse(self,
             hybrid,
             bayes,
             markov,
             copula,
             entropy,
             wavelet,
             population_penalty,
             xgb,
             dnn,
             lstm):

        H  = np.array(hybrid)
        B  = np.array(bayes)
        M  = np.array(markov)
        C  = np.array(copula)
        E  = np.array(entropy)
        W  = np.array(wavelet)
        PP = np.array(population_penalty)
        XG = np.array(xgb)
        DN = np.array(dnn)
        LS = np.array(lstm)

        fused = (
            self.weights[0]*H  +
            self.weights[1]*B  +
            self.weights[2]*M  +
            self.weights[3]*C  +
            self.weights[4]*E  +
            self.weights[5]*W  -
            self.weights[6]*PP +
            self.weights[7]*XG +
            self.weights[8]*DN +
            self.weights[9]*LS
        )

        return self._normalize(fused).tolist()
"""
# =========================
# selector/ranking.py
# =========================
files["selector/ranking.py"] = r"""
import numpy as np

class RankingEngine:
    def score_masterbias(self, combo, masterbias):
        return sum(masterbias[n] for n in combo)

    def score_diversity(self, combo, all_combos):
        score = 0
        s = set(combo)
        for c in all_combos:
            overlap = len(s.intersection(c))
            score += (len(combo) - overlap)
        return score

    def score_montecarlo(self, combo, draws, trials=500000):
        if not draws:
            return 0
        hits = 0
        cset = set(combo)
        T = len(draws)
        for _ in range(trials):
            d = draws[np.random.randint(0, T)]["numbers"]
            hits += len(cset.intersection(d))
        return hits / trials

    def rank(self, combos, masterbias, draws):
        scored = []
        for c in combos:
            s1 = self.score_masterbias(c, masterbias)
            s2 = self.score_montecarlo(c, draws)
            s3 = self.score_diversity(c, combos)
            total = (0.6*s1) + (0.3*s2) + (0.1*s3)
            scored.append((total, c))
        scored.sort(reverse=True, key=lambda x: x[0])
        return [c for _, c in scored]
"""

# =========================
# selector/selection.py
# =========================
files["selector/selection.py"] = r"""
class SelectionEngine:
    def __init__(self, top_k=20, min_distance=2):
        self.top_k = top_k
        self.min_distance = min_distance

    def hamming_distance(self, c1, c2):
        return len(set(c1).difference(c2)) + len(set(c2).difference(c1))

    def diversified_selection(self, ranked):
        selected = []
        for combo in ranked:
            good = True
            for s in selected:
                if self.hamming_distance(combo, s) < self.min_distance:
                    good = False
                    break
            if good:
                selected.append(combo)
            if len(selected) >= self.top_k:
                break
        return selected

    def select_top(self, ranked_combos):
        return self.diversified_selection(ranked_combos)
"""
# =========================
# generator/gen_5lotto.py
# =========================
files["generator/gen_5lotto.py"] = r"""
import random

class Gen5Lotto:
    def __init__(self, max_n=90):
        self.max_n = max_n
        self.size = 5

    def generate_candidates(self, masterbias, count=5000):
        mb = masterbias[1:self.max_n+1]
        mb = [m/(sum(mb)+1e-9) for m in mb]

        candidates = []
        for _ in range(count):
            combo = random.choices(range(1, self.max_n+1), weights=mb, k=self.size)
            combo = sorted(set(combo))
            if len(combo) == self.size:
                candidates.append(combo)
        return candidates

    def build_final(self, masterbias, filters, ranking, selection, draws,
                    past_big_hits, past_hits_by_level, population_table):

        raw = self.generate_candidates(masterbias)

        filt = []
        for c in raw:
            if filters.filter(c, "5", past_big_hits, past_hits_by_level, population_table):
                filt.append(c)

        if not filt:
            return []

        ranked = ranking.rank(filt, masterbias, draws)
        final = selection.select_top(ranked)
        return final
"""

# =========================
# generator/gen_6lotto.py
# =========================
files["generator/gen_6lotto.py"] = r"""
import random

class Gen6Lotto:
    def __init__(self, max_n=45):
        self.max_n = max_n
        self.size = 6

    def generate_candidates(self, masterbias, count=6000):
        mb = masterbias[1:self.max_n+1]
        mb = [m/(sum(mb)+1e-9) for m in mb]

        candidates = []
        for _ in range(count):
            combo = random.choices(range(1, self.max_n+1), weights=mb, k=self.size)
            combo = sorted(set(combo))
            if len(combo) == self.size:
                candidates.append(combo)
        return candidates

    def build_final(self, masterbias, filters, ranking, selection, draws,
                    past_big_hits, past_hits_by_level, population_table):

        raw = self.generate_candidates(masterbias)

        filt = []
        for c in raw:
            if filters.filter(c, "6", past_big_hits, past_hits_by_level, population_table):
                filt.append(c)

        if not filt:
            return []

        ranked = ranking.rank(filt, masterbias, draws)
        final = selection.select_top(ranked)
        return final
"""

# =========================
# generator/gen_7lotto.py
# =========================
files["generator/gen_7lotto.py"] = r"""
import random

class Gen7Lotto:
    def __init__(self, max_n=35):
        self.max_n = max_n
        self.size = 7

    def generate_candidates(self, masterbias, count=7000):
        mb = masterbias[1:self.max_n+1]
        mb = [m/(sum(mb)+1e-9) for m in mb]

        candidates = []
        for _ in range(count):
            combo = random.choices(range(1, self.max_n+1), weights=mb, k=self.size)
            combo = sorted(set(combo))
            if len(combo) == self.size:
                candidates.append(combo)
        return candidates

    def build_final(self, masterbias, filters, ranking, selection, draws,
                    past_big_hits, past_hits_by_level, population_table):

        raw = self.generate_candidates(masterbias)

        filt = []
        for c in raw:
            if filters.filter(c, "7", past_big_hits, past_hits_by_level, population_table):
                filt.append(c)

        if not filt:
            return []

        ranked = ranking.rank(filt, masterbias, draws)
        final  = selection.select_top(ranked)
        return final
"""

# =========================
# generator/gen_joker.py
# =========================
files["generator/gen_joker.py"] = r"""
import random

class GenJoker:
    def __init__(self):
        self.size = 6

    def generate_candidates(self, masterbias, count=10000):
        digit_bias = [masterbias[n] if n < len(masterbias) else 1 for n in range(10)]
        digit_bias = [x/(sum(digit_bias)+1e-9) for x in digit_bias]

        candidates = []
        for _ in range(count):
            num = [
                random.choices(range(10), weights=digit_bias, k=1)[0]
                for _ in range(self.size)
            ]
            candidates.append(num)
        return candidates

    def build_final(self, masterbias, filters, ranking, selection, past_joker_hits):

        raw = self.generate_candidates(masterbias)

        filt = []
        for num in raw:
            if not filters.joker_match_exclusion(num, past_joker_hits):
                filt.append(num)

        if not filt:
            return []

        scored = []
        for c in filt:
            mb_score = sum(
                masterbias[d] if d < len(masterbias) else 0
                for d in c
            )
            scored.append((mb_score, c))

        scored.sort(reverse=True, key=lambda x: x[0])
        ranked = [c for _, c in scored]

        final = selection.select_top(ranked)
        return final
"""
# =========================
# ui/main.py
# =========================
files["ui/main.py"] = r"""
import json
from core.loader import GameLoader
from core.feature_engine import FeatureEngine
from core.bias_hybrid import HybridBiasEngine
from core.bias_bayes import BayesBiasEngine
from core.bias_markov import MarkovBiasEngine
from core.penalty_population import PopulationPenaltyEngine
from core.bias_entropy import EntropyBiasEngine
from core.bias_wavelet import WaveletBiasEngine
from core.copula_engine import CopulaEngine
from core.filters import Filters

from fusion.masterbias import MasterBiasFusion
from optimizers.rl_optimizer import RLOptimizer
from optimizers.genetic_optimizer import GeneticOptimizer

from selector.ranking import RankingEngine
from selector.selection import SelectionEngine

from generator.gen_5lotto import Gen5Lotto
from generator.gen_6lotto import Gen6Lotto
from generator.gen_7lotto import Gen7Lotto
from generator.gen_joker import GenJoker


class MacicBallSystem:
    def __init__(self):
        self.loader = GameLoader()
        self.feature_engine = FeatureEngine()
        self.hybrid = HybridBiasEngine()
        self.bayes = BayesBiasEngine()
        self.markov = MarkovBiasEngine()
        self.pop = PopulationPenaltyEngine()
        self.ent = EntropyBiasEngine()
        self.wav = WaveletBiasEngine()
        self.cop = CopulaEngine()
        self.filters = Filters()

        self.ranking = RankingEngine()
        self.selection = SelectionEngine(top_k=5)

        self.rl = RLOptimizer()

        self.fusion = MasterBiasFusion()

        self.gen5 = Gen5Lotto()
        self.gen6 = Gen6Lotto()
        self.gen7 = Gen7Lotto()
        self.genj = GenJoker()

    def build_masterbias(self, draws):
        feats = self.feature_engine.compute(draws)

        hybrid = self.hybrid.compute(draws)
        bayes  = self.bayes.compute(draws)
        markov = self.markov.compute(draws)
        pop    = self.pop.compute(draws)
        ent    = self.ent.compute(draws)
        wav    = self.wav.compute(draws)
        cop    = self.cop.compute(draws)

        xgb = hybrid
        dnn = bayes
        lstm = ent

        master = self.fusion.fuse(
            hybrid, bayes, markov, cop, ent, wav, pop, xgb, dnn, lstm
        )
        return master

    def run_all(self):
        draws5 = self.loader.load_otos()
        draws6 = self.loader.load_hatos()
        draws7 = self.loader.load_skandi()
        drawsJ = self.loader.load_joker()

        mb5 = self.build_masterbias(draws5)
        mb6 = self.build_masterbias(draws6)
        mb7 = self.build_masterbias(draws7)
        mbJ = self.build_masterbias(drawsJ)

        hits_empty = []
        past_by_level = {4: [], 5: [], 6: [], 7: []}
        pop_tab = {}

        out5 = self.gen5.build_final(mb5, self.filters, self.ranking, self.selection,
                                     draws5, hits_empty, past_by_level, pop_tab)
        out6 = self.gen6.build_final(mb6, self.filters, self.ranking, self.selection,
                                     draws6, hits_empty, past_by_level, pop_tab)
        out7 = self.gen7.build_final(mb7, self.filters, self.ranking, self.selection,
                                     draws7, hits_empty, past_by_level, pop_tab)
        outJ = self.genj.build_final(mbJ, self.filters, self.ranking, self.selection,
                                     [])

        return {
            "otos": out5,
            "hatos": out6,
            "skandi": out7,
            "joker": outJ,
        }


if __name__ == "__main__":
    system = MacicBallSystem()
    results = system.run_all()
    print(json.dumps(results, indent=4))
"""

# =========================
# requirements.txt
# =========================
files["requirements.txt"] = r"""
pandas
openpyxl
numpy
"""
