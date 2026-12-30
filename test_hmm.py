"""Tests use mathematical signals only. No webcam, photos or packages required."""
from itertools import product
import math
from pathlib import Path
import random
import tempfile
import unittest

import hmm
import start


def trial(kind, hz=20, seconds=2.5, sign=1, cross=0.12):
    # A different motion generator from the starter training data.
    rng = random.Random(18)
    rows = []
    for k in range(round(hz*seconds)+1):
        t = k/hz
        phase = 2*math.pi*0.86*t
        pitch = 9*sign*(1-math.cos(phase)) if kind=="nod" else 12*sign*math.sin(phase)
        yaw = cross*pitch
        if kind=="shake":
            pitch, yaw = yaw, pitch
        rows.append([t, 4+pitch+rng.uniform(-0.4,0.4), -3+yaw+rng.uniform(-0.4,0.4)])
    return rows


def samples():
    return {key:[trial(key, hz=hz) for hz in (15,20,24)] for key in hmm.LABELS}


class MathTests(unittest.TestCase):
    def test_forward_matches_enumeration(self):
        model = hmm.HMM("nod")
        obs = [1, 1, 0, 2, 2]
        total = 0
        for path in product(range(3),repeat=len(obs)):
            p = model.start[path[0]]*model.emit[path[0]][obs[0]]
            for t in range(1,len(obs)):
                p *= model.trans[path[t-1]][path[t]]*model.emit[path[t]][obs[t]]
            total += p
        self.assertAlmostEqual(total, math.exp(model.log_likelihood(obs)), places=12)

    def test_em_updates_probabilities(self):
        model = hmm.HMM("shake")
        old = model.emit[0][3]
        model.fit([[3,3,3,0,4,4,4],[4,4,0,3,3]]*4)
        self.assertNotAlmostEqual(old,model.emit[0][3])
        for row in [model.start]+model.trans+model.emit:
            self.assertAlmostEqual(sum(row),1,places=12)
            self.assertTrue(all(0<x<1 for x in row))

    def test_order_matters(self):
        m = hmm.HMM("nod")
        self.assertGreater(m.log_likelihood([1,1,1,0,2,2,2]),m.log_likelihood([1,2,1,0,2,1,2]))

    def test_long_sequence_numerically_stable(self):
        self.assertTrue(math.isfinite(hmm.HMM("nod").log_likelihood([1,4,3,5]*300)))


class GestureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = hmm.train()

    def test_tempo_and_direction(self):
        for label in hmm.LABELS:
            for hz in (8,12,20,30):
                for sign in (-1,1):
                    out = hmm.classify(self.models, trial(label,hz,sign=sign))
                    self.assertEqual(out["label"],label)

    def test_camera_noise(self):
        rows = [[i/20,0.28*(-1)**i,0.23*math.sin(i)] for i in range(40)]
        self.assertEqual(hmm.classify(self.models,rows)["label"],"still")

    def test_no_one_way_turn(self):
        trace = [[i/20,0,min(20,i*1.7)] for i in range(40)]
        self.assertNotIn(hmm.classify(self.models,trace)["label"],hmm.LABELS)

    def test_diagonal_ambiguous(self):
        trace = [[i/20,10*math.sin(i/3),10*math.sin(i/3)] for i in range(40)]
        self.assertNotIn(hmm.classify(self.models,trace)["label"],hmm.LABELS)

    def test_training_label_validation(self):
        with self.assertRaises(hmm.Guidance):
            hmm.training_observations("nod",trial("shake"))
        with self.assertRaises(hmm.Guidance):
            hmm.train({"nod":[],"shake":[]})

    def test_bad_measurements(self):
        for rows in ([], None, [[0,1,0],[0,1,0]], [[0,1,2],[0.9,4,6]],
                     [[0,1,2],[0.1,float("nan"),3]]):
            with self.assertRaises(hmm.Guidance):
                hmm.classify(self.models,rows)


class StorageTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name)/"profile"/"motions.csv"
        self.session = start.Session(self.file)

    def test_live_classification_writes_nothing(self):
        self.session.call("classify", {"rows":trial("nod")})
        self.assertFalse(self.file.exists())

    def test_save_export_load_delete(self):
        state = self.session.call("train",{"samples":samples()})
        self.assertTrue(state["personal"])
        second = start.Session(self.file)
        self.assertEqual(self.session.samples, second.samples)
        self.assertEqual(self.session.models["nod"].emit,second.models["nod"].emit)
        self.assertEqual(second.call("export",{})["csv"].encode(),self.file.read_bytes())
        self.assertEqual(second.call("classify",{"rows":trial("shake",18)})["label"],"shake")
        self.assertFalse(second.call("reset",{"confirm":True})["personal"])
        self.assertFalse(self.file.exists())

    def test_invalid_training_preserves_old_data(self):
        self.session.train_and_save(samples())
        before = self.file.read_bytes()
        with self.assertRaises(hmm.Guidance):
            self.session.train_and_save({"nod":[]})
        self.assertEqual(self.file.read_bytes(),before)

    def test_broken_file_uses_starter(self):
        self.file.parent.mkdir()
        self.file.write_text("header\ngarbage")
        self.assertTrue(start.Session(self.file).status()["warning"])


if __name__ == "__main__":
    unittest.main()
