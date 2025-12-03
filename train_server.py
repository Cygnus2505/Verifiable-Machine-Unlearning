
import torch
from torch.utils.data import DataLoader

from model_utils import (
    ARTIFACT_DIR,
    SimpleMLP,
    evaluate,
    load_mnist_subset,
    save_json,
    train_model,
    set_seed,
)

N_SAMPLES = 50
SEED = 17
BATCH_SIZE = 64
EPOCHS = 3
LR = 1e-3
def main() -> None:
    set_seed(SEED)
    subset, indices = load_mnist_subset(N_SAMPLES, SEED)
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False)

    model = SimpleMLP()
    train_model(model, loader, epochs=EPOCHS, lr=LR, device="cpu")
    acc = evaluate(model, loader, device="cpu")
    print(f"Baseline trained on {N_SAMPLES} samples. accuracy={acc:.3f}")

    weights_path = ARTIFACT_DIR / "baseline_model.pth"
    torch.save(model.state_dict(), weights_path)
    save_json(ARTIFACT_DIR / "train_indices.json", indices)
    print(f"Saved baseline weights to {weights_path}")


if __name__ == "__main__":
    main()
