"""Run: python -m unittest discover -s tests -v   (no GPU, camera or API key needed)"""
import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from signbridge.features import *
from signbridge.data import make_synthetic, block_split, group_split, random_split
from signbridge.decoder import (StreamCommitter, CommitterConfig, LexiconDecoder, Slot, load_lexicon, cer, levenshtein)
from signbridge.llm import rerank_candidates, CallableClient, parse_json
from signbridge.coach import verify_message, diagnose, build_kb, GroundedCoach, template_message
from signbridge.calibrate import SignerCalibrator
from signbridge.runtime import Bundle, Session
from signbridge.models import make_sklearn

D = make_synthetic(n_per_class=48, n_signers=4, seed=1)


def onehot(c, p=0.9):
    v = np.full(26, (1 - p) / 25); v[c] = p; return v


class TestFeatures(unittest.TestCase):
    def test_legacy_roundtrip(self):
        for layout in ("interleaved", "grouped"):
            X = hands_to_legacy(D["hands"][:50], D["present"][:50], layout)
            h, p = legacy_to_hands(X, layout)
            self.assertTrue(np.allclose(h, D["hands"][:50] * D["present"][:50, :, None, None]))
            self.assertEqual(X.shape[1], LEGACY_DIM)

    def test_invariance(self):
        rng = np.random.default_rng(0)
        H, P = D["hands"][:200], D["present"][:200]
        H2, P2 = augment(H, P, rng, AugConfig(rot_z=40, scale=(0.5, 1.5), shift=0.2))
        self.assertLess(np.abs(invariant_features(H, P) - invariant_features(H2, P2)).max(), 1e-5)

    def test_all_perturbations_finite(self):
        rng = np.random.default_rng(0)
        for name, cfg in PERTURBATIONS.items():
            H, P = augment(D["hands"][:100], D["present"][:100], rng, cfg)
            self.assertTrue(np.isfinite(invariant_features(H, P)).all(), name)

    def test_feature_dim(self):
        self.assertEqual(invariant_features(D["hands"][:5], D["present"][:5]).shape, (5, FEAT_DIM))


class TestSplits(unittest.TestCase):
    def test_block_disjoint(self):
        tr, va, te = block_split(D["y"], D["order"])
        self.assertEqual(len(set(tr) & set(te)) + len(set(tr) & set(va)) + len(set(va) & set(te)), 0)
        self.assertTrue(len(te) > 0 and len(va) > 0)

    def test_group_disjoint(self):
        tr, va, te = group_split(D["groups"], D["y"])
        g = D["groups"]
        self.assertEqual(len(set(g[tr]) & set(g[te])), 0)
        self.assertEqual(len(set(g[tr]) & set(g[va])), 0)


class TestDecoder(unittest.TestCase):
    cfg = CommitterConfig()

    def run_stream(self, plan, fps=30):
        """plan: list of (letter|None, seconds)"""
        c, t, out = StreamCommitter(self.cfg), 0.0, []
        for letter, dur in plan:
            for _ in range(int(dur * fps)):
                out += c.step(t, None if letter is None else onehot(letter)); t += 1 / fps
        return out

    def test_commit_and_space(self):
        ev = self.run_stream([(0, 1.0), (None, 0.3), (1, 1.0), (None, 2.2)])
        self.assertEqual([k for k, _ in ev], ["slot", "slot", "space"])

    def test_long_hold_does_not_repeat(self):
        ev = self.run_stream([(0, 4.0)])
        self.assertEqual(len([e for e in ev if e[0] == "slot"]), 1)

    def test_double_letter_needs_release(self):
        ev = self.run_stream([(11, 1.0), (None, 0.5), (11, 1.0)])   # L, release, L
        self.assertEqual(len([e for e in ev if e[0] == "slot"]), 2)

    def test_flicker_ignored(self):
        ev = self.run_stream([(0, 0.2), (5, 0.1), (0, 0.2)])
        self.assertEqual(len(ev), 0)

    def slots(self, word, wrong=None):
        out = []
        for i, ch in enumerate(word):
            c = ord(ch) - 65
            if wrong and i in wrong:
                p = onehot(wrong[i], 0.55); p[c] += 0.35; p /= p.sum()      # confused, true letter second
                out.append(Slot(0, p))
            else:
                out.append(Slot(0, onehot(c)))
        return out

    def test_lexicon_fixes_substitution(self):
        dec = LexiconDecoder({"RAVI": np.log(.5), "RAJU": np.log(.5)})
        c = dec.decode(self.slots("RAVI", {2: ord("W") - 65}))
        self.assertEqual(c[0].word, "RAVI")

    def test_oov_is_preserved(self):
        dec = LexiconDecoder({"RAVI": np.log(.5), "RAJU": np.log(.5)})
        c = dec.decode(self.slots("ZOYA"))
        self.assertEqual(c[0].word, "ZOYA")
        self.assertFalse(c[0].in_lexicon)

    def test_dropped_letter(self):
        dec = LexiconDecoder({"PRIYA": 0.0, "PRIYAN": -1.0})
        self.assertEqual(dec.decode(self.slots("PRYA"))[0].word, "PRIYA")

    def test_cer(self):
        self.assertEqual(levenshtein("KITTEN", "SITTING"), 3)
        self.assertAlmostEqual(cer(["AB"], ["AB"]), 0.0)

    def test_seed_lexicon_loads(self):
        lex = load_lexicon(Path(__file__).resolve().parents[1] / "data" / "lexicon_in.txt")
        self.assertGreater(len(lex), 100)


class TestLLMConstraint(unittest.TestCase):
    def cands(self):
        dec = LexiconDecoder({"ANIL": 0.0, "ANITA": 0.0})
        return dec.decode([Slot(0, onehot(c, 0.6)) for c in (0, 13, 8, 11)])

    def test_valid_choice(self):
        cs = self.cands()
        w, info = rerank_candidates(cs, CallableClient(lambda p: {"choice": 1}))
        self.assertEqual(w, cs[1].word); self.assertTrue(info["llm_called"])

    def test_invented_choice_rejected(self):
        cs = self.cands()
        for bad in ({"choice": 99}, {"choice": "ANITA"}, {"word": "HELLO"}, None, {"choice": True}):
            w, info = rerank_candidates(cs, CallableClient(lambda p, b=bad: b))
            self.assertEqual(w, cs[0].word); self.assertTrue(info["rejected"])

    def test_no_client_is_offline_top1(self):
        cs = self.cands()
        self.assertEqual(rerank_candidates(cs, None)[0], cs[0].word)

    def test_parse_json_fenced(self):
        self.assertEqual(parse_json('```json\n{"choice": 2}\n```'), {"choice": 2})


class TestCoachVerifier(unittest.TestCase):
    diag = {"expected_hands": 1, "observed_hands": 1, "ok": False, "discrepancies": [
        {"hand": 0, "finger": "index", "expected": "extended", "observed": "curled", "angle_deg": 80, "action": "straighten"},
        {"hand": 0, "finger": "ring", "expected": "curled", "observed": "extended", "angle_deg": 170, "action": "curl"}]}

    def test_good(self):
        ok, iss = verify_message("Nice try! Straighten your index finger and curl your ring finger in.", self.diag)
        self.assertTrue(ok, iss)

    def test_wrong_direction(self):
        self.assertFalse(verify_message("Curl your index finger.", self.diag)[0])

    def test_uncalled_finger(self):
        self.assertFalse(verify_message("Straighten your index finger and bend your pinky.", self.diag)[0])

    def test_other_language_and_degrees(self):
        self.assertFalse(verify_message("In ASL you straighten your index finger.", self.diag)[0])
        self.assertFalse(verify_message("Straighten your index finger by 40 degrees.", self.diag)[0])

    def test_blanket_and_unspecific(self):
        self.assertFalse(verify_message("Straighten every finger.", self.diag)[0])
        self.assertFalse(verify_message("Keep practising, you are close!", self.diag)[0])

    def test_two_hand_claim(self):
        self.assertFalse(verify_message("Use both hands and straighten your index finger.", self.diag)[0])

    def test_too_long(self):
        self.assertFalse(verify_message("Straighten your index finger. Curl your ring finger. Keep going. Great.", self.diag)[0])


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tr, va, te = group_split(D["groups"], D["y"], 3)
        cls.tr, cls.te = tr, te
        cls.F = invariant_features(D["hands"], D["present"])
        cls.clf = make_sklearn("svm", 1, True).fit(cls.F[tr], D["y"][tr])
        cls.kb = build_kb(D["hands"][tr], D["present"][tr], D["y"][tr])

    def test_accuracy_on_unseen_signers(self):
        self.assertGreater((self.clf.predict(self.F[self.te]) == D["y"][self.te]).mean(), 0.85)

    def test_session_transcribes_word(self):
        rng = np.random.default_rng(0)
        pred = self.clf.predict(self.F[self.te])
        acc = {c: (pred[D["y"][self.te] == c] == c).mean() for c in range(26)}
        best = [c for c in sorted(acc, key=acc.get, reverse=True)][:5]      # letters this synthetic model handles well
        word = "".join(chr(65 + c) for c in best)
        pools = {c: self.te[D["y"][self.te] == c] for c in range(26)}
        lex = {word: 0.0, "RAVI": 0.0}
        s = Session(Bundle(self.clf), self.kb, lex, None)
        t, fps = 0.0, 30
        for ch in word:
            idx = pools[ord(ch) - 65]; start = rng.integers(0, max(1, len(idx) - 26))
            for k in range(26):                                     # ~0.87 s hold of consecutive frames
                i = idx[min(start + k, len(idx) - 1)]
                s.update(t, D["hands"][i], D["present"][i]); t += 1 / fps
            for _ in range(6):
                s.update(t, None, None); t += 1 / fps
        for _ in range(int(2.2 * fps)):
            s.update(t, None, None); t += 1 / fps
        self.assertEqual(s.transcript(raw=True), word)
        self.assertEqual(s.transcript(), word)

    def test_practice_feedback_is_grounded(self):
        c = 3
        i = self.te[D["y"][self.te] == c][0]
        coach = GroundedCoach(self.kb, None)
        r = coach.coach("DEFG"[0], D["hands"][i], D["present"][i])
        self.assertIn(r["source"], ("template", "correct"))
        # an LLM that hallucinates is rejected and replaced by the template
        bad = CallableClient(lambda p: {"message": "In ASL, curl your pinky 40 degrees and use both hands."})
        coach2 = GroundedCoach(self.kb, bad)
        wrong = self.te[D["y"][self.te] == 5][0]
        r2 = coach2.coach("A", D["hands"][wrong], D["present"][wrong])
        self.assertNotIn("ASL", r2["text"])

    def test_calibrator_roundtrip(self):
        cal = SignerCalibrator.from_training(self.clf, self.F[self.tr], D["y"][self.tr]).fit(self.F[self.te][:200], D["y"][self.te][:200])
        cal.save("/tmp/prof.npz")
        cal2 = SignerCalibrator.from_training(self.clf, self.F[self.tr], D["y"][self.tr]).load("/tmp/prof.npz")
        self.assertTrue(np.allclose(cal.predict_proba(self.F[self.te][:20]), cal2.predict_proba(self.F[self.te][:20])))


if __name__ == "__main__":
    unittest.main()
