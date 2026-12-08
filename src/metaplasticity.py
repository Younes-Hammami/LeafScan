"""
metaplasticity.py — Importance des poids (Fisher), mise à jour métaplastique, et EWC.

Méthode : adaptation guidée par la Fisher, *inspirée* de la métaplasticité
-------------------------------------------------------------------------
Laborieux et al. (2021, Nature Communications) protègent les poids d'un réseau binarisé en
atténuant leurs mises à jour selon f = 1 - tanh²(m·|W_h|), où W_h est le poids caché (sa
« consolidation » grandit avec l'apprentissage). Ce n'est PAS ce que fait ce module :
  - notre réseau est un EfficientNet-B0 à poids réels, pas un réseau binarisé ;
  - la variable de consolidation est l'importance Ω de chaque poids pour la tâche olive, estimée
    par la diagonale de la Fisher, et non l'amplitude du poids ;
  - Ω est calculée une fois après l'olive et reste fixe pendant l'apprentissage des pommes ;
  - l'atténuation s'applique à la mise à jour finale de l'optimiseur (voir plus bas).
On parle donc d'une adaptation « guidée par la Fisher, inspirée de la métaplasticité ».

Pour chaque poids partagé θ_i :  Δθ_i (appliqué) = f_i · Δθ_i (Adam),  f_i = 1 - tanh²(m · Ω_i)
  - Ω_i ≈ 0 (inutile pour l'olive) -> f_i ≈ 1 : le poids apprend librement les pommes ;
  - Ω_i grand                       -> f_i ≈ 0 : le poids est figé ;
  - m = 0 -> f = 1 partout : fine-tuning ordinaire, à l'identique (testé bit à bit).

Pourquoi atténuer la mise à jour et pas le gradient : Adam divise le gradient par sa propre
amplitude moyenne (√v). Multiplier le gradient d'un poids par une constante f laisse donc la
mise à jour d'Adam presque inchangée, et la protection serait quasi nulle. On laisse Adam faire
son pas, puis on ramène chaque poids à  θ_avant + f · (θ_après - θ_avant).
Conséquence à connaître : les moments internes d'Adam (m_t, v_t) sont calculés sur les gradients
NON atténués ; ils évoluent comme pour un fine-tuning ordinaire. Seul le déplacement appliqué aux
poids est atténué. Le weight decay d'Adam fait partie du pas, donc il est atténué lui aussi.

Fisher (même estimateur pour la métaplasticité et pour EWC)
-----------------------------------------------------------
F_i = moyenne sur les images olive d'entraînement de (∂ log p(y | x) / ∂θ_i)²,
calculée image par image (gradient par échantillon, batch de 1), réseau en mode eval.
  - "empirical" (défaut) : y = vraie étiquette ;
  - "true"              : y tiré de la distribution prédite p(·|x) (Fisher « vraie »), en comparaison.
compute_fisher_minibatch() donne l'approximation par mini-batch (carré du gradient moyen d'un batch),
uniquement pour la comparer à l'estimateur par échantillon : elle n'est pas la même quantité.
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HALF_PROTECTION = math.atanh(math.sqrt(0.5))   # m·Ω = 0.8814  ->  f = 0.5


# ---------------------------------------------
# FISHER
# ---------------------------------------------
def _labels_for(logits, y, kind, generator):
    if kind == "empirical":
        return y
    if kind == "true":
        probs = F.softmax(logits.detach(), dim=1)
        return torch.multinomial(probs.cpu(), 1, generator=generator).squeeze(1).to(logits.device)
    raise ValueError(f"Unknown Fisher kind '{kind}' (empirical | true)")


def compute_fisher(model, crop, dataset, named_params, device, kind="empirical", seed=0,
                   num_workers=0, log_every=500):
    """
    Diagonale de la Fisher, estimateur par échantillon (batch de 1).
    named_params : [(nom, paramètre)] sur lesquels calculer l'importance.
    Retourne ({nom: tenseur F}, nombre d'images).
    """
    was_training = model.training
    model.eval()
    params = [p for _, p in named_params]
    flags = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(True)
    fisher = [torch.zeros_like(p, device=device) for p in params]
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=num_workers)
    n = 0
    for x, y in loader:
        x, y = x.to(device), torch.as_tensor(y).to(device)
        logits = model(x, crop)
        target = _labels_for(logits, y, kind, gen)
        nll = F.cross_entropy(logits, target)              # -log p(target | x), une seule image
        grads = torch.autograd.grad(nll, params)
        for acc, g in zip(fisher, grads):
            acc.add_(g.detach() ** 2)
        n += 1
        if log_every and n % log_every == 0:
            print(f"  Fisher ({kind}) {n}/{len(dataset)}", flush=True)
    for p, f in zip(params, flags):
        p.requires_grad_(f)
    model.train(was_training)
    return {name: acc / n for (name, _), acc in zip(named_params, fisher)}, n


def compute_fisher_minibatch(model, crop, dataset, named_params, device, batch_size=32, num_workers=0):
    """
    Approximation par mini-batch : (gradient moyen du batch)² × taille du batch, moyennée sur les batches.
    Comme E[(moyenne des g)²] = F/B + (E[g])², ce n'est pas F : sert seulement de comparaison.
    """
    was_training = model.training
    model.eval()
    params = [p for _, p in named_params]
    flags = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(True)
    fisher = [torch.zeros_like(p, device=device) for p in params]
    nb = 0
    for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers):
        x, y = x.to(device), torch.as_tensor(y).to(device)
        loss = F.cross_entropy(model(x, crop), y)
        for acc, g in zip(fisher, torch.autograd.grad(loss, params)):
            acc.add_(g.detach() ** 2 * x.size(0))
        nb += 1
    for p, f in zip(params, flags):
        p.requires_grad_(f)
    model.train(was_training)
    return {name: acc / nb for (name, _), acc in zip(named_params, fisher)}


def accumulate_importance(importances, mode="sum"):
    """
    Importance cumulée sur plusieurs cultures déjà apprises (une Fisher par culture, mêmes clés).
      - "sum" (défaut, comme EWC en ligne) : Ω = Σ_k F_k ;
      - "max" : Ω = max_k F_k, un poids est protégé autant que pour la culture où il compte le plus.
    """
    importances = list(importances)
    if not importances:
        raise ValueError("accumulate_importance: empty list")
    keys = list(importances[0])
    if any(list(imp) != keys for imp in importances[1:]):
        raise KeyError("accumulate_importance: the importances do not cover the same parameters")
    out = {}
    for k in keys:
        stack = torch.stack([imp[k].float() for imp in importances])
        if mode == "sum":
            out[k] = stack.sum(0)
        elif mode == "max":
            out[k] = stack.max(0).values
        else:
            raise ValueError(f"Unknown accumulation mode '{mode}' (sum | max)")
    return out


def flatten(importance):
    return torch.cat([v.detach().flatten().float().cpu() for v in importance.values()])


def importance_stats(importance, quantiles=(0.5, 0.8, 0.9, 0.95, 0.99, 0.999)):
    v = flatten(importance).numpy().astype(np.float64)
    per_layer = {n: float(t.float().mean()) for n, t in importance.items()}
    return {
        "num_weights": int(v.size),
        "mean": float(v.mean()), "std": float(v.std()), "max": float(v.max()),
        "frac_zero": float((v == 0).mean()),
        "quantiles": {f"{q:g}": float(np.quantile(v, q)) for q in quantiles},
        "share_of_total_in_top_1pct": float(np.sort(v)[-max(1, v.size // 100):].sum() / max(v.sum(), 1e-300)),
        "top_layers_by_mean": sorted(per_layer.items(), key=lambda kv: -kv[1])[:10],
    }


def compare_estimators(a, b, sample=200_000, seed=0):
    """Corrélation de Spearman et recouvrement des top-5 % entre deux estimations d'importance."""
    from scipy.stats import spearmanr
    va, vb = flatten(a).numpy(), flatten(b).numpy()
    idx = np.random.default_rng(seed).choice(va.size, size=min(sample, va.size), replace=False)
    k = max(1, va.size // 20)
    top_a, top_b = set(np.argpartition(-va, k)[:k]), set(np.argpartition(-vb, k)[:k])
    return {"spearman": float(spearmanr(va[idx], vb[idx]).correlation),
            "top5pct_overlap": len(top_a & top_b) / k,
            "mean_ratio_b_over_a": float(vb.mean() / max(va.mean(), 1e-300))}


def calibrate_m(importance, protect_fracs):
    """
    m tel que les `frac` poids les plus importants reçoivent au plus la moitié de leur mise à jour :
    f(Ω_q) = 0.5  <=>  m = atanh(√0.5) / Ω_q,  Ω_q = quantile (1 - frac) de l'importance.
    """
    v = flatten(importance).numpy().astype(np.float64)
    out = []
    for frac in protect_fracs:
        omega_q = float(np.quantile(v, 1 - frac))
        if omega_q <= 0:
            raise ValueError(f"Quantile {1 - frac:g} of the importance is 0: cannot calibrate m for frac={frac}")
        m = HALF_PROTECTION / omega_q
        f = 1 - np.tanh(m * v) ** 2
        out.append({"protect_frac": frac, "omega_q": omega_q, "m": m,
                    "frac_f_below_0.5": float((f < 0.5).mean()),
                    "frac_f_below_0.1": float((f < 0.1).mean()),
                    "mean_f": float(f.mean())})
    return out


# ---------------------------------------------
# MISE À JOUR MÉTAPLASTIQUE
# ---------------------------------------------
def plasticity_factors(importance, m):
    return {n: 1.0 - torch.tanh(m * omega) ** 2 for n, omega in importance.items()}


class MetaplasticUpdate:
    """
    Enveloppe optimizer.step() : pour chaque paramètre protégé,
        θ <- θ_avant + f · (θ_après_Adam - θ_avant)
    Seuls les poids où f < 1 sont modifiés, donc m = 0 reproduit exactement le fine-tuning ordinaire.
    """

    def __init__(self, named_params, importance, m):
        self.m = float(m)
        self.params = [(n, p) for n, p in named_params if n in importance]
        missing = [n for n, _ in named_params if n not in importance]
        if missing:
            raise KeyError(f"No importance for {len(missing)} parameter(s), e.g. {missing[:3]}")
        self.factors = {n: f.to(p.device) for (n, p), f in
                        zip(self.params, plasticity_factors({n: importance[n] for n, _ in self.params}, m).values())}

    @torch.no_grad()
    def step(self, optimizer):
        before = {n: p.detach().clone() for n, p in self.params} if self.m != 0 else None
        optimizer.step()
        if before is None:
            return
        for n, p in self.params:
            f = self.factors[n]
            p.copy_(torch.where(f < 1, before[n] + f * (p - before[n]), p))

    def summary(self):
        f = torch.cat([v.flatten().cpu() for v in self.factors.values()])
        return {"m": self.m, "mean_f": float(f.mean()), "frac_f_below_0.5": float((f < 0.5).float().mean())}


# ---------------------------------------------
# EWC (Kirkpatrick et al., 2017)
# ---------------------------------------------
class EWCPenalty:
    """λ/2 · Σ_i F_i (θ_i - θ*_i)²  avec θ* = poids après l'olive et F = la même Fisher que la métaplasticité."""

    def __init__(self, named_params, fisher, lam):
        self.lam = float(lam)
        self.params = [(n, p) for n, p in named_params]
        self.fisher = {n: fisher[n].to(p.device) for n, p in self.params}
        self.anchor = {n: p.detach().clone() for n, p in self.params}

    def __call__(self):
        total = sum((self.fisher[n] * (p - self.anchor[n]) ** 2).sum() for n, p in self.params)
        return 0.5 * self.lam * total
