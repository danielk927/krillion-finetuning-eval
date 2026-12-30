"""Train GRPO from a fused model. Validation and checkpoints every 25 steps."""

import argparse
from pathlib import Path

from mlx_lm import load

from krillion.checkpoint import check_settings
from krillion.grpo import train
from krillion.splits import ROOT, load_split

LR = 1e-6
MAX_STEPS = 300


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", required=True, help="fused RFT model directory, or a model id")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--resume", action="store_true", help="continue from the last checkpoint")
    args = parser.parse_args()

    name = f"grpo_s{args.seed}" if args.lr == LR else f"grpo_s{args.seed}_lr{args.lr:g}"
    out = ROOT / "runs" / name
    if out.exists() and not args.resume:
        parser.error(f"{out} already exists: pass --resume to continue it, or delete it")
    model, tokenizer = load(args.init)
    init = Path(args.init)
    # A model id is kept as given; a directory is resolved, because it may be typed differently.
    source = str(init.resolve()) if init.exists() else args.init
    check_settings(out, {"init": source, "seed": args.seed, "lr": args.lr})
    train(
        model,
        tokenizer,
        load_split("train"),
        load_split("val"),
        out,
        args.seed,
        args.lr,
        args.max_steps,
    )


if __name__ == "__main__":
    main()
