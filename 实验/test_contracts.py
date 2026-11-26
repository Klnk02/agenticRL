"""Regression checks; run with python -m unittest discover -s 实验 -p 'test_*.py'."""
import hashlib
import unittest

from score_to_mask import MASKS, ROWS, SCORER, SCORER_FILE, oracle


class ContractTests(unittest.TestCase):
    def test_upstream_bytes(self):
        self.assertEqual(hashlib.sha256(SCORER_FILE.read_bytes()).hexdigest(),
                         '497c6e32b708d0bc8803b5a048ca5983de7756eb9c146abdc56e6f5d28767189')

    def test_real_score_and_format(self):
        for text, strict, flex in [('answer: 4', 0, 1), ('#### 4', 1, 1), ('#### 4 then #### 8', 0, 0)]:
            with self.subTest(text=text):
                for method, expected in [('strict', strict), ('flexible', flex)]:
                    self.assertEqual(SCORER.compute_score(text, '4', method=method), expected)

    def test_real_score_to_fixture(self):
        uids = [r[0] for r in ROWS]
        strict = [SCORER.compute_score(t, gt) for _, t, gt in ROWS]
        flex = [SCORER.compute_score(t, gt, method='flexible') for _, t, gt in ROWS]
        self.assertEqual(oracle(uids, strict, MASKS), [[.5, 0, .5, 0], [0]*4, [-.5, 0, -.5, 0], [0]*4])
        self.assertEqual(oracle(uids, flex, MASKS), [[0]*4 for _ in ROWS])

    def test_mask_negative_control(self):
        # Same score and uid: using attention as loss mask leaks advantage onto a tool token.
        score, uids = [1, 0], ['A', 'A']
        right = oracle(uids, score, [[1, 0, 1, 0]] * 2)
        wrong = oracle(uids, score, [[1, 1, 1, 0]] * 2)
        self.assertEqual(right[0][1], 0)
        self.assertNotEqual(wrong[0][1], 0)

    def test_uid_shuffle_invariant(self):
        uids, scores = ['A', 'B', 'A', 'B'], [1, 0, 0, 0]
        orig = oracle(uids, scores, MASKS)
        order = [2, 1, 3, 0]
        self.assertEqual(oracle([uids[i] for i in order], [scores[i] for i in order],
                                [MASKS[i] for i in order]), [orig[i] for i in order])
        self.assertNotEqual(orig, oracle(['A', 'A', 'B', 'B'], scores, MASKS))


if __name__ == '__main__':
    unittest.main()
