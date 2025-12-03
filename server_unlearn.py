
import argparse
from typing import Iterable, List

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

BATCH_SIZE = 32
EPOCHS = 3 
LR = 5e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FORGET_SEED_BASE = 12345





def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--forget-idx",
        type=int,
        required=True,
        help="Global MNIST index to delete (must be in the training subset).",
    )
    args = parser.parse_args()

    indices = load_json(ARTIFACT_DIR / "train_indices.json")
    if args.forget_idx not in indices:
        raise SystemExit(f"Index {args.forget_idx} not in training subset.")

    remaining = [idx for idx in indices if idx != args.forget_idx]
    subset = load_mnist_by_indices(remaining)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(FORGET_SEED_BASE + args.forget_idx)
    loader = DataLoader(subset, batch_size=BATCH_SIZE, shuffle=False, generator=gen)

    set_seed(FORGET_SEED_BASE + args.forget_idx)
    model = SimpleMLP()
    train_model(model, loader, epochs=EPOCHS, lr=LR, device=DEVICE)
    torch.save(model.state_dict(), ARTIFACT_DIR / "unlearned_model.pth")
    save_json(ARTIFACT_DIR / "current_forget.json", {"forget_idx": args.forget_idx})
    print(f"Server retrained without idx={args.forget_idx}. Model sent to client for verification.")


if __name__ == "__main__":
    main()
