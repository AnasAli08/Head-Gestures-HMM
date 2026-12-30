"""Check the same four synthetic motions offered by the web interface."""
import math
from pathlib import Path
import unittest
import hmm


def trace(kind):
    rows = []
    for i in range(61):
        active = 15 * math.sin(4 * math.pi * i / 60)
        noise = 0.8 * math.sin(i / 6)
        pitch, yaw = {
            'nod': (active, noise),
            'shake': (noise, active),
            'turn': (0, min(21, i * 0.72)),
            'still': (0, 0),
        }[kind]
        rows.append([i / 20, round(pitch, 3), round(yaw, 3)])
    return rows


class SampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = hmm.train()

    def test_sample_buttons(self):
        for kind, expected in [('nod', 'nod'), ('shake', 'shake'),
                               ('turn', 'pending'), ('still', 'still')]:
            with self.subTest(kind=kind):
                self.assertEqual(hmm.classify(self.models, trace(kind))['label'], expected)

    def test_turn_needs_reversal_even_with_higher_shake_score(self):
        result = hmm.classify(self.models, trace('turn'))
        self.assertGreater(result['scores']['shake'], result['scores']['nod'])
        self.assertEqual(result['label'], 'pending')
