"""
Tests de l'apprentissage continu (CPU, quelques secondes).

  .venv\\Scripts\\python -m unittest discover -s tests -v

Vérifie :
  - le MultiHeadNet reproduit exactement le modèle olive d'origine ;
  - la BatchNorm reste gelée (statistiques ET gamma/beta), même après model.train() ;
  - m = 0 donne exactement le fine-tuning ordinaire (bit à bit) ;
  - avec une importance connue, le déplacement appliqué vaut f · déplacement d'Adam ;
  - la tête olive ne bouge pas pendant l'entraînement pomme ;
  - la Fisher est bien calculée par échantillon (et diffère de l'approximation mini-batch) ;
  - EWC : pénalité nulle au point d'ancrage, gradient = λ F (θ - θ*).
"""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from metaplasticity import (EWCPenalty, MetaplasticUpdate, calibrate_m, compute_fisher,  # noqa: E402
                            compute_fisher_minibatch, plasticity_factors)
from model import build_model, save_checkpoint  # noqa: E402
from multihead import MultiHeadNet, from_olive_checkpoint  # noqa: E402

IMG = 64
torch.set_num_threads(4)


def randomize_bn(model, seed=0):
    """Statistiques BN non triviales, pour que les tests de gel aient un sens."""
    g = torch.Generator().manual_seed(seed)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.running_mean.copy_(torch.randn(m.running_mean.shape, generator=g) * 0.1)
            m.running_var.copy_(torch.rand(m.running_var.shape, generator=g) + 0.5)


def make_olive_checkpoint(tmp):
    torch.manual_seed(0)
    olive = build_model("efficientnet_b0", 3, pretrained=False)
    randomize_bn(olive)
    path = Path(tmp) / "olive.pth"
    save_checkpoint(path, olive, "efficientnet_b0", 224, ["Healthy", "olive_peacock_spot", "aculus_olearius"])
    return olive.eval(), path


def two_head(path):
    model, _ = from_olive_checkpoint(path)
    torch.manual_seed(1)
    model.add_head("apple", 4)
    model.freeze_batchnorm()
    return model


def batch(n=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, 3, IMG, IMG, generator=g), torch.randint(0, 4, (n,), generator=g)


def train_steps(model, steps, update=None, seed=0, ewc=None):
    """Quelques pas d'entraînement pomme ; retourne le modèle (modifié sur place)."""
    model.set_backbone_trainable(True)
    model.set_heads_trainable({"apple"})
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    torch.manual_seed(seed)
    for s in range(steps):
        x, y = batch(seed=100 + s)
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(x, "apple"), y)
        if ewc is not None:
            loss = loss + ewc()
        loss.backward()
        (update.step(opt) if update else opt.step())
    return model


class TestMultiHead(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.olive, cls.path = make_olive_checkpoint(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_olive_predictions_identical(self):
        model = two_head(self.path).eval()
        x, _ = batch(6)
        with torch.no_grad():
            self.assertTrue(torch.equal(self.olive(x), model(x, "olive")))

    def test_real_olive_checkpoint_if_present(self):
        real = ROOT / "models" / "best_efficientnet_b0.pth"
        if not real.exists():
            self.skipTest("models/best_efficientnet_b0.pth absent")
        from model import load_checkpoint
        orig, _ = load_checkpoint(real)
        model, meta = from_olive_checkpoint(real)
        x, _ = batch(2)
        with torch.no_grad():
            self.assertTrue(torch.equal(orig(x), model(x, "olive")))
        self.assertEqual(meta["class_ids"], ["Healthy", "olive_peacock_spot", "aculus_olearius"])

    def test_batchnorm_frozen_after_train_call(self):
        model = two_head(self.path)
        bn_before = {k: v.clone() for k, v in model.state_dict().items()
                     if any(s in k for s in ("running_mean", "running_var", "num_batches_tracked"))}
        affine_before = [p.clone() for bn in model.bn_modules() for p in bn.parameters()]
        model.train()
        self.assertTrue(all(not bn.training for bn in model.bn_modules()))
        self.assertTrue(all(not p.requires_grad for bn in model.bn_modules() for p in bn.parameters()))
        self.assertTrue(model.heads["apple"].training)          # le reste est bien en mode train
        train_steps(model, 3)
        model.train(True)
        self.assertTrue(all(not bn.training for bn in model.bn_modules()))
        sd = model.state_dict()
        for k, v in bn_before.items():
            self.assertTrue(torch.equal(sd[k], v), k)
        for a, b in zip(affine_before, [p for bn in model.bn_modules() for p in bn.parameters()]):
            self.assertTrue(torch.equal(a, b))

    def test_olive_head_untouched(self):
        model = two_head(self.path)
        before = copy.deepcopy(model.heads["olive"].state_dict())
        train_steps(model, 3)
        for k, v in model.heads["olive"].state_dict().items():
            self.assertTrue(torch.equal(v, before[k]), k)

    def test_backbone_actually_trains(self):
        model = two_head(self.path)
        w0 = model.features[0][0].weight.clone()
        train_steps(model, 2)
        self.assertFalse(torch.equal(w0, model.features[0][0].weight))


class TestMetaplasticUpdate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _, cls.path = make_olive_checkpoint(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def random_importance(self, model, seed=0):
        g = torch.Generator().manual_seed(seed)
        return {n: torch.rand(p.shape, generator=g) ** 4 for n, p in model.shared_named_parameters()}

    def test_m0_matches_plain_finetuning_bitwise(self):
        plain = train_steps(two_head(self.path), 4)
        meta_model = two_head(self.path)
        update = MetaplasticUpdate(meta_model.shared_named_parameters(), self.random_importance(meta_model), m=0.0)
        meta_model = train_steps(meta_model, 4, update=update)
        for (k, a), b in zip(plain.state_dict().items(), meta_model.state_dict().values()):
            self.assertTrue(torch.equal(a, b), k)

    def test_scaled_update_equals_factor_times_adam_step(self):
        importance = self.random_importance(two_head(self.path))
        m = 5.0
        start = two_head(self.path)
        plain = train_steps(copy.deepcopy(start), 1)
        meta_model = copy.deepcopy(start)
        update = MetaplasticUpdate(meta_model.shared_named_parameters(), importance, m=m)
        train_steps(meta_model, 1, update=update)
        factors = plasticity_factors(importance, m)
        p0, pp, pm = (dict(mm.named_parameters()) for mm in (start, plain, meta_model))
        moved_less = 0
        for n, f in factors.items():
            d_plain = pp[n] - p0[n]
            d_meta = pm[n] - p0[n]
            torch.testing.assert_close(d_meta, f * d_plain, rtol=1e-4, atol=1e-7)
            moved_less += int((d_meta.abs() <= d_plain.abs() + 1e-9).all())
        self.assertEqual(moved_less, len(factors))
        # les poids les plus importants bougent nettement moins que les moins importants
        all_f = torch.cat([f.flatten() for f in factors.values()])
        self.assertLess(float(all_f.min()), 0.05)
        self.assertGreater(float(all_f.max()), 0.99)
        # les têtes ne sont pas concernées par l'atténuation
        torch.testing.assert_close(pm["heads.apple.1.weight"], pp["heads.apple.1.weight"])

    def test_calibrate_m(self):
        model = two_head(self.path)
        imp = self.random_importance(model)
        for row in calibrate_m(imp, [0.01, 0.2]):
            self.assertAlmostEqual(row["frac_f_below_0.5"], row["protect_frac"], delta=0.002)


class TestFisherAndEWC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _, path = make_olive_checkpoint(cls.tmp.name)
        cls.model = two_head(path)
        cls.params = cls.model.shared_named_parameters()[-6:]     # quelques couches suffisent
        x, _ = batch(6, seed=3)
        cls.data = TensorDataset(x, torch.tensor([0, 1, 2, 0, 1, 2]))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_fisher_is_per_sample_mean_of_squared_grads(self):
        fisher, n = compute_fisher(self.model, "olive", self.data, self.params, "cpu", log_every=0)
        self.assertEqual(n, 6)
        self.model.eval()
        manual = {name: torch.zeros_like(p) for name, p in self.params}
        for x, y in self.data:
            nll = F.cross_entropy(self.model(x[None], "olive"), y[None])
            for (name, _), g in zip(self.params, torch.autograd.grad(nll, [p for _, p in self.params])):
                manual[name] += g ** 2 / 6
        for name in manual:
            torch.testing.assert_close(fisher[name], manual[name], rtol=1e-4, atol=1e-10)
        mb = compute_fisher_minibatch(self.model, "olive", self.data, self.params, "cpu", batch_size=6)
        self.assertFalse(all(torch.allclose(fisher[k], mb[k]) for k in fisher))   # quantité différente

    def test_true_fisher_runs_and_differs(self):
        emp, _ = compute_fisher(self.model, "olive", self.data, self.params, "cpu", kind="empirical", log_every=0)
        tru, _ = compute_fisher(self.model, "olive", self.data, self.params, "cpu", kind="true", log_every=0)
        self.assertTrue(all((v >= 0).all() for v in tru.values()))
        self.assertFalse(all(torch.equal(emp[k], tru[k]) for k in emp))

    def test_ewc_penalty_and_gradient(self):
        fisher = {n: torch.rand(p.shape) for n, p in self.params}
        ewc = EWCPenalty(self.params, fisher, lam=7.0)
        self.assertEqual(float(ewc()), 0.0)
        name, p = self.params[0]
        with torch.no_grad():
            p.add_(0.01)
        try:
            g, = torch.autograd.grad(ewc(), [p])
            torch.testing.assert_close(g, 7.0 * fisher[name] * 0.01 * torch.ones_like(p), rtol=1e-3, atol=1e-9)
        finally:
            with torch.no_grad():
                p.sub_(0.01)


if __name__ == "__main__":
    unittest.main()
