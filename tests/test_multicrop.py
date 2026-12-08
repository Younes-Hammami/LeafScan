"""
Tests de l'étape 3 (5 cultures) — CPU, quelques secondes.

  .venv\\Scripts\\python -m unittest discover -s tests -v

Vérifie :
  - ajouter une 3e tête ne change pas les sorties des deux premières (bit à bit) ;
  - la Fisher cumulée vaut la somme (ou le max) des Fishers par culture ;
  - m = 0 reproduit encore exactement le fine-tuning ordinaire avec 3 têtes et une importance cumulée ;
  - apprendre une 3e culture ne touche ni la tête olive ni la tête pomme ;
  - PlantVillage : identifiant de photo, groupes par feuille, et aucune feuille à cheval sur deux splits.
"""

import copy
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

from crop_data import (SEQ_GAP, assign_groups, boundary_exclusions, norm, photo_id, seq_key,  # noqa: E402
                       split_groups)
from metaplasticity import MetaplasticUpdate, accumulate_importance, compute_fisher  # noqa: E402
from test_continual import batch, make_olive_checkpoint, two_head  # noqa: E402

torch.set_num_threads(4)


def three_head(path):
    model = two_head(path)
    torch.manual_seed(2)
    model.add_head("tomato", 10)
    return model


def train_steps(model, crop, steps, update=None):
    model.set_backbone_trainable(True)
    model.set_heads_trainable({crop})
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-4)
    for s in range(steps):
        x, _ = batch(seed=200 + s)
        y = torch.randint(0, model.heads[crop][1].out_features, (x.size(0),), generator=torch.Generator().manual_seed(s))
        model.train()
        opt.zero_grad()
        F.cross_entropy(model(x, crop), y).backward()
        (update.step(opt) if update else opt.step())
    return model


class TestThreeHeads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _, cls.path = make_olive_checkpoint(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_adding_third_head_keeps_first_two_outputs(self):
        model = two_head(self.path).eval()
        x, _ = batch(5)
        with torch.no_grad():
            before = {c: model(x, c) for c in ("olive", "apple")}
            model.add_head("tomato", 10)
            model.eval()
            for c, out in before.items():
                self.assertTrue(torch.equal(out, model(x, c)), c)
            self.assertEqual(model(x, "tomato").shape, (5, 10))

    def test_third_crop_training_leaves_old_heads_untouched(self):
        model = three_head(self.path)
        heads = {c: copy.deepcopy(model.heads[c].state_dict()) for c in ("olive", "apple")}
        train_steps(model, "tomato", 3)
        for c, sd in heads.items():
            for k, v in model.heads[c].state_dict().items():
                self.assertTrue(torch.equal(v, sd[k]), f"{c}.{k}")

    def test_m0_matches_plain_finetuning_with_accumulated_importance(self):
        g = torch.Generator().manual_seed(0)
        shared = three_head(self.path).shared_named_parameters()
        imp = accumulate_importance([{n: torch.rand(p.shape, generator=g) for n, p in shared} for _ in range(2)])
        plain = train_steps(three_head(self.path), "tomato", 3)
        meta = three_head(self.path)
        meta = train_steps(meta, "tomato", 3, MetaplasticUpdate(meta.shared_named_parameters(), imp, m=0.0))
        for (k, a), b in zip(plain.state_dict().items(), meta.state_dict().values()):
            self.assertTrue(torch.equal(a, b), k)

    def test_accumulated_importance_changes_update_when_m_positive(self):
        g = torch.Generator().manual_seed(1)
        shared = three_head(self.path).shared_named_parameters()
        imp = accumulate_importance([{n: torch.rand(p.shape, generator=g) for n, p in shared} for _ in range(2)])
        plain = train_steps(three_head(self.path), "tomato", 1)
        meta = three_head(self.path)
        meta = train_steps(meta, "tomato", 1, MetaplasticUpdate(meta.shared_named_parameters(), imp, m=5.0))
        start = dict(three_head(self.path).named_parameters())
        pp, pm = dict(plain.named_parameters()), dict(meta.named_parameters())
        n = "features.0.0.weight"
        self.assertLess(float((pm[n] - start[n]).abs().sum()), float((pp[n] - start[n]).abs().sum()))


class TestAccumulatedFisher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        _, path = make_olive_checkpoint(cls.tmp.name)
        cls.model = three_head(path)
        cls.params = cls.model.shared_named_parameters()[-6:]
        x, _ = batch(6, seed=3)
        cls.olive = TensorDataset(x, torch.tensor([0, 1, 2, 0, 1, 2]))
        cls.apple = TensorDataset(x.flip(0), torch.tensor([0, 1, 2, 3, 0, 1]))
        cls.tomato = TensorDataset(x * 0.5, torch.tensor([0, 9, 3, 4, 5, 6]))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def fisher(self, crop, ds):
        return compute_fisher(self.model, crop, ds, self.params, "cpu", log_every=0)[0]

    def test_sum_of_per_crop_fishers(self):
        fs = [self.fisher("olive", self.olive), self.fisher("apple", self.apple), self.fisher("tomato", self.tomato)]
        acc = accumulate_importance(fs, "sum")
        self.assertEqual(list(acc), [n for n, _ in self.params])
        for n in acc:
            torch.testing.assert_close(acc[n], fs[0][n] + fs[1][n] + fs[2][n])
        # cumul étape par étape = cumul global (ordre d'accumulation sans effet)
        step = accumulate_importance([accumulate_importance(fs[:2], "sum"), fs[2]], "sum")
        for n in acc:
            torch.testing.assert_close(step[n], acc[n])

    def test_max_mode_and_errors(self):
        fs = [self.fisher("olive", self.olive), self.fisher("apple", self.apple)]
        acc = accumulate_importance(fs, "max")
        for n in acc:
            torch.testing.assert_close(acc[n], torch.maximum(fs[0][n], fs[1][n]))
        with self.assertRaises(KeyError):
            accumulate_importance([fs[0], {k: v for k, v in list(fs[1].items())[:-1]}])
        with self.assertRaises(ValueError):
            accumulate_importance([])


class TestPlantVillageGrouping(unittest.TestCase):
    def test_names(self):
        self.assertEqual(norm("Pepper,_bell___healthy"), norm("Pepper__bell___healthy"))
        self.assertEqual(norm("Tomato___Spider_mites Two-spotted_spider_mite"),
                         norm("Tomato_Spider_mites_Two_spotted_spider_mite"))
        self.assertEqual(photo_id("0a1b2c-3d___RS_HL 9159.JPG"), "rs_hl 9159")
        self.assertEqual(photo_id("0a1b___Mt.N.V_HL 6067_final_masked.jpg"), "mt.n.v_hl 6067")
        self.assertEqual(seq_key("rs_erly.b 7821"), ("rs_erly.b", 7821))
        self.assertIsNone(seq_key("no_number_here"))

    def synthetic(self, n_leaves=120, per_leaf=4, mapped_frac=0.5, seed=0):
        """Feuilles = numéros consécutifs ; une partie seulement est dans la carte officielle."""
        rng = np.random.default_rng(seed)
        recs, leaf_map, num = [], {"A": {}, "B": {}}, 1000
        for leaf in range(n_leaves):
            folder = "A" if leaf % 2 else "B"
            mapped = rng.random() < mapped_frac
            for _ in range(int(rng.integers(per_leaf - 1, per_leaf + 2))):
                pid = f"xx_hl {num}"
                num += 1
                if mapped:
                    leaf_map[folder][pid] = str(leaf)
                recs.append({"rel": f"{folder}/{pid}.jpg", "folder": folder, "label": int(folder == "A"),
                             "pid": pid, "true_leaf": leaf})
        return recs, leaf_map

    def test_official_leaf_never_split_and_boundaries_excluded(self):
        recs, leaf_map = self.synthetic()
        assign_groups(recs, leaf_map)
        y = np.array([r["label"] for r in recs])
        g = np.array([r["group"] for r in recs])
        which = split_groups(y, g, seed=42)
        excl = boundary_exclusions(recs, which)
        self.assertTrue(all(recs[i]["kind"] == "seq" for i in excl))     # seules les images sans carte sont exclues
        sets = {}
        for i, r in enumerate(recs):
            if r["kind"] == "leaf":
                sets.setdefault(r["true_leaf"], set()).add(which[i])
        self.assertTrue(all(len(v) == 1 for v in sets.values()))         # carte officielle : jamais coupée
        # une image sans carte gardée n'a aucune voisine proche dans un autre split
        nums = {i: seq_key(r["pid"])[1] for i, r in enumerate(recs)}
        for i, r in enumerate(recs):
            if r["kind"] != "seq" or i in excl:
                continue
            for j, s in enumerate(recs):
                if j != i and s["folder"] == r["folder"] and abs(nums[i] - nums[j]) <= SEQ_GAP:
                    self.assertEqual(which[i], which[j])

    def test_duplicate_pairs_merge_groups(self):
        recs, _ = self.synthetic(n_leaves=6, mapped_frac=0.0)
        assign_groups(recs, {}, dup_pairs=[(0, len(recs) - 1)])
        self.assertEqual(recs[0]["group"], recs[-1]["group"])


if __name__ == "__main__":
    unittest.main()
