"""Live SignBridge application.

    python -m signbridge.live --model-dir trained_models --task models/hand_landmarker.task

Keys   TAB mode (fingerspell <-> practice)   Q/Esc quit
 fingerspell: ENTER finish word | BACKSPACE delete | X clear | L toggle Gemini spelling repair | C calibrate to you
 practice   : , / . previous / next target letter | G ask Gemini coach (verified) | C calibrate to you
The MediaPipe hand_landmarker.task file is the same one used by the original project (models/hand_landmarker.task).
"""
from __future__ import annotations
import argparse, threading, time
from pathlib import Path
import numpy as np

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
               (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def main():
    import cv2, mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    from .runtime import Bundle, Session, LETTERS
    from .decoder import load_lexicon
    from .coach import load_kb, GroundedCoach
    from .llm import GeminiClient
    from .calibrate import calibrator_from_stats
    from .features import invariant_features

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="trained_models"); ap.add_argument("--task", default="models/hand_landmarker.task")
    ap.add_argument("--kb", default="knowledge_base/isl_alphabet.json"); ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--lexicon", default="data/lexicon_in.txt"); ap.add_argument("--personal-lexicon", default="data/personal_lexicon.txt")
    ap.add_argument("--add-word", action="append", default=[], help="extra names to expect, e.g. --add-word ZAINAB")
    ap.add_argument("--profile", default="trained_models/signer_profile.npz")
    a = ap.parse_args()

    bundle = Bundle.load(a.model_dir)
    lex_files = [p for p in (a.lexicon, a.personal_lexicon) if Path(p).exists()]
    lexicon = load_lexicon(*lex_files, extra=a.add_word)
    kb = load_kb(a.kb) if Path(a.kb).exists() else None
    client = GeminiClient()
    llm_on = client.available
    stats = Path(a.model_dir) / "source_stats.npz"
    if stats.exists():
        bundle.calibrator = calibrator_from_stats(bundle.model, stats)
        if Path(a.profile).exists():
            bundle.calibrator.load(a.profile)
        else:
            bundle.calibrator = None
    sess = Session(bundle, kb, lexicon, client if llm_on else None)
    coach_tpl = GroundedCoach(kb, None) if kb else None
    coach_llm = GroundedCoach(kb, client) if (kb and client.available) else None

    opts = vision.HandLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=a.task),
                                        running_mode=vision.RunningMode.VIDEO, num_hands=2,
                                        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
                                        min_tracking_confidence=0.5)
    detector = vision.HandLandmarker.create_from_options(opts)
    cap = cv2.VideoCapture(a.camera)
    mode, cal = "fingerspell", None            # cal: dict(state, idx, F, y)
    tip, llm_tip, tip_t = "", "", 0.0
    t0, last_ts = time.perf_counter(), -1

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok: break
        frame = cv2.flip(frame, 1)                                   # mirror view; landmarks come from the flipped image
        t = time.perf_counter() - t0
        ts = max(int(t * 1000), last_ts + 1); last_ts = ts
        res = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
        hands, present = np.zeros((2, 21, 3)), np.zeros(2, bool)
        for i, hl in enumerate(res.hand_landmarks[:2]):
            hands[i] = [[l.x, l.y, l.z] for l in hl]; present[i] = True
        h, w = frame.shape[:2]
        for i in range(2):
            if present[i]:
                pts = [(int(x * w), int(y * h)) for x, y, _ in hands[i]]
                for p, q in CONNECTIONS: cv2.line(frame, pts[p], pts[q], (0, 200, 0), 2)
                for p in pts: cv2.circle(frame, p, 3, (0, 0, 255), -1)

        any_hand = bool(present.any())
        if cal is not None:                                             # ---- calibration wizard (no transcript updates)
            letter = LETTERS[cal["idx"]]
            msg = f"Calibrate: show letter {letter}, press SPACE to record ({cal['idx'] + 1}/26)  [N skip]"
            if cal["state"] == "rec":
                msg = f"Recording {letter}... hold steady ({len(cal['buf'])}/20)"
                if any_hand:
                    cal["buf"].append(invariant_features(hands[None], present[None])[0])
                if len(cal["buf"]) >= 20:
                    cal["F"] += cal["buf"]; cal["y"] += [cal["idx"]] * len(cal["buf"])
                    cal["buf"], cal["state"], cal["idx"] = [], "wait", cal["idx"] + 1
                    if cal["idx"] >= 26:
                        c = calibrator_from_stats(bundle.model, stats, alpha=0.5).fit(np.array(cal["F"]), np.array(cal["y"]))
                        c.save(a.profile); bundle.calibrator = c; cal = None
            cv2.putText(frame, msg if cal else "Calibration saved.", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            sess.update(t, hands if any_hand else None, present if any_hand else None)
            L = sess.last
            cv2.putText(frame, f"[{mode}]  seen: {L['letter'] or '-'}  conf {L['conf']:.2f}"
                               f"{'  (calibrated)' if bundle.calibrator else ''}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            if mode == "fingerspell":
                cv2.putText(frame, sess.transcript() or "...", (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                if sess.words and sess.words[-1].raw != sess.words[-1].final:
                    cv2.putText(frame, f"raw: {sess.words[-1].raw}  (repaired{' by LLM' if sess.words[-1].llm.get('llm_called') else ''})",
                                (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
            else:
                ok_now = L["letter"] == sess.target
                cv2.putText(frame, f"Practise: {sess.target}   {'MATCH' if ok_now else ''}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (0, 255, 0) if ok_now else (0, 165, 255), 2)
                if coach_tpl and any_hand and t - tip_t > 0.4:
                    tip, tip_t = coach_tpl.coach(sess.target, hands, present)["text"], t
                cv2.putText(frame, tip, (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                if llm_tip: cv2.putText(frame, llm_tip[:110], (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 120), 1)
        cv2.imshow("SignBridge", frame)
        k = cv2.waitKey(1) & 0xFF
        if k in (27, ord("q")): break
        elif k == 9: mode = "practice" if mode == "fingerspell" else "fingerspell"
        elif k == ord("c") and cal is None: cal = {"state": "wait", "idx": 0, "F": [], "y": [], "buf": []}
        elif cal is not None and k == 32 and cal["state"] == "wait": cal["state"] = "rec"
        elif cal is not None and k == ord("n") and cal["state"] == "wait": cal["idx"] = min(25, cal["idx"] + 1)
        elif mode == "fingerspell" and cal is None:
            if k == 13: sess.finalize_word()
            elif k == 8: sess.backspace()
            elif k == ord("x"): sess.clear()
            elif k == ord("l"):
                sess.llm = None if sess.llm else (client if client.available else None)
        elif mode == "practice" and cal is None:
            if k == ord("."): sess.target = LETTERS[(LETTERS.index(sess.target) + 1) % 26]
            elif k == ord(","): sess.target = LETTERS[(LETTERS.index(sess.target) - 1) % 26]
            elif k == ord("g") and coach_llm and any_hand:
                snap = (sess.target, hands.copy(), present.copy())
                def ask(s=snap):
                    nonlocal llm_tip
                    r = coach_llm.coach(s[0], s[1], s[2]); llm_tip = f"[{r['source']}] {r['text']}"
                threading.Thread(target=ask, daemon=True).start()
    cap.release(); cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
