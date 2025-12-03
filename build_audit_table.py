
from typing import Iterable, List, Dict

import torch
from torch.utils.data import DataLoader

from model_utils import (
    ARTIFACT_DIR,
    SimpleMLP,
    load_json,
    load_mnist_by_indices,
    mnist_dataset,
    save_json,
    train_model,
    set_seed,
)

FORGET_EPOCHS = 3
BATCH_SIZE = 32
LR = 5e-4
FORGET_SEED_BASE = 12345


def _predicted_classes(model: SimpleMLP, indices: Iterable[int]) -> List[int]:
    dataset = mnist_dataset()
    preds = []
    model.eval()
    with torch.no_grad():
        for idx in indices:
            x, _ = dataset[idx]
            logits = model(x.unsqueeze(0))
            prob = torch.sigmoid(logits).item()
            preds.append(int(prob >= 0.5))
    return preds


def build_audit_table_for_indices(indices: List[int]) -> None:
    if not indices:
        raise SystemExit("No training indices available to build the audit table.")

    flip_sets: Dict[str, List[int]] = {}

    baseline_model = SimpleMLP()
    baseline_model.load_state_dict(torch.load(ARTIFACT_DIR / "baseline_model.pth", map_location="cpu"))
    baseline_preds = _predicted_classes(baseline_model, indices)

    for i, forget_idx in enumerate(indices):
        remaining = [idx for idx in indices if idx != forget_idx]
        subset = load_mnist_by_indices(remaining)
        gen = torch.Generator(device="cpu")
        gen.manual_seed(FORGET_SEED_BASE + forget_idx)
        loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False, generator=gen)

        set_seed(FORGET_SEED_BASE + forget_idx)
        model = SimpleMLP()
        train_model(model, loader, epochs=FORGET_EPOCHS, lr=LR, device="cpu")
        new_preds = _predicted_classes(model, indices)

        flips = [idx for idx, base_pred, new_pred in zip(indices, baseline_preds, new_preds) if base_pred != new_pred]
        flip_sets[str(forget_idx)] = flips
        print(f"[{i + 1}/{len(indices)}] stored {len(flips)} flips for removing idx={forget_idx}")

    save_json(
        ARTIFACT_DIR / "audit_table.json",
        {"indices": indices, "flip_sets": flip_sets},
    )
    print("Audit table ready.")


def main() -> None:
    indices = load_json(ARTIFACT_DIR / "train_indices.json")
    if not indices:
        raise SystemExit("Run train_server.py first.")
    build_audit_table_for_indices(indices)


if __name__ == "__main__":
    main()
