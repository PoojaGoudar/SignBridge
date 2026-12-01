"""python -m signbridge.selfcheck  - verifies the environment (GPU, MediaPipe, API key) and runs a tiny GPU training smoke test."""
import importlib, json, os, time

def main():
    print("== packages")
    for m in ("numpy", "pandas", "sklearn", "cv2", "mediapipe", "torch", "google.genai", "dotenv"):
        try:
            mod = importlib.import_module(m); print(f"  OK   {m} {getattr(mod, '__version__', '')}")
        except Exception as e:
            print(f"  MISSING {m}  ({type(e).__name__})")
    try:
        from .torch_models import device_report, TorchClassifier
        rep = device_report(); print("== torch/GPU\n" + json.dumps(rep, indent=1, default=str))
        from .data import make_synthetic
        d = make_synthetic(n_per_class=24, n_signers=2)
        for arch in ("mlp", "transformer"):
            t = time.perf_counter()
            clf = TorchClassifier(arch, epochs=3).fit(d["hands"], d["present"], d["y"], verbose=False)
            from .features import invariant_features
            acc = float((clf.predict(invariant_features(d["hands"], d["present"])) == d["y"]).mean())
            print(f"  {arch}: 3 epochs in {time.perf_counter() - t:.1f}s, train acc {acc:.2f}")
    except ImportError:
        print("== torch not installed: GPU models disabled (scikit-learn path still works)")
    from .llm import GeminiClient
    c = GeminiClient(); print("== Gemini key found:", c.available, "| models:", c.models)
    if c.available:
        print("  test call ->", c.generate_text("Reply with the single word: ready", max_tokens=10), "| used:", c.last_model)

if __name__ == "__main__":
    main()
