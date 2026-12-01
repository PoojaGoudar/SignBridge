"""Write a synthetic landmark CSV in the legacy 127-feature layout (+label, +signer) to exercise the real-CSV code path.
Synthetic data is for smoke tests only."""
import sys; sys.path.insert(0, ".")
from signbridge.data import save_synthetic_csv
print(save_synthetic_csv("data/synthetic_landmarks.csv", n_per_class=48, n_signers=6, seed=0))
