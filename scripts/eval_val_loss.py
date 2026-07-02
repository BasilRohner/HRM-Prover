"""Offline validation-loss / accuracy for a trained checkpoint.

pretrain.py has no in-training eval (the eval hook is a TODO), so this supplies
the "validation loss decreases" signal by running a prepared val V1Dataset dir
through the same loss path the trainer uses. Reuses inference_load_checkpoint so
the model (and EMA weights) match training exactly.

Usage:
  python scripts/eval_val_loss.py --ckpt checkpoints/lean_hrm_S \
      --val-data /data/lean_val --device cuda [--batch-max-length 16384]
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, ".")
from models.common import wrap_tensor
from dataset_new import V1Dataset, V1DatasetConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-data", required=True, help="Prepared V1Dataset dir (prepare_sft_data output).")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ckpt-epoch", type=int, default=None)
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--batch-max-length", type=int, default=16384)
    ap.add_argument("--wandb", action="store_true", help="Log val metrics to W&B (project=$WANDB_PROJECT, group=$WANDB_RUN_GROUP).")
    ap.add_argument("--arch", default="hrm", help="Run label for W&B (hrm|transformer).")
    ap.add_argument("--step", type=int, default=None, help="W&B step (e.g. training epoch) for a val-loss curve.")
    args = ap.parse_args()

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29570")
    import torch.distributed as dist
    if not dist.is_initialized():
        backend = "nccl" if (args.device.startswith("cuda") and torch.cuda.is_available()) else "gloo"
        dist.init_process_group(backend=backend, rank=0, world_size=1)

    from simple_inference_engine import inference_load_checkpoint
    ckpt = inference_load_checkpoint(args.ckpt, args.ckpt_epoch, not args.no_ema, device=args.device)
    model = ckpt.model.eval()

    ds = V1Dataset(V1DatasetConfig(
        seed=0, dataset_path=args.val_data, batch_max_length=args.batch_max_length,
        drop_last_batch=False, target_only=True, rank=0, num_replicas=1))

    tot_loss = tot_correct = tot_tokens = 0.0
    exact_correct = exact_total = 0.0
    with torch.inference_mode():
        for batch, scalars in ds:
            batch = {k: v.to(args.device) for k, v in batch.items()}
            batch = batch | {k: wrap_tensor(torch.tensor(v, device=args.device)) for k, v in scalars.items()}
            _, loss, metrics = model(carry=None, batch=batch, bp_steps=2)
            valid = metrics["loss"][1].item()
            tot_loss += loss.item() * valid
            tot_tokens += valid
            tot_correct += metrics["accuracy"][0].item()
            exact_correct += metrics["exact_accuracy"][0].item()
            exact_total += metrics["exact_accuracy"][1].item()

    mean_loss = tot_loss / max(1, tot_tokens)
    token_acc = tot_correct / max(1, tot_tokens)
    exact_acc = exact_correct / max(1, exact_total)
    print(f"val_loss={mean_loss:.4f}  token_acc={token_acc:.4f}  exact_acc={exact_acc:.4f}  "
          f"(tokens={int(tot_tokens)}, seqs={int(exact_total)})")

    if args.wandb:
        import os as _os
        import wandb
        wandb.init(
            project=_os.environ.get("WANDB_PROJECT", "hrm-lean-prover"),
            group=_os.environ.get("WANDB_RUN_GROUP") or None,
            name=f"eval-{args.arch}-S-lean", job_type="eval",
            settings=wandb.Settings(_disable_stats=True),
        )
        wandb.log({"val/loss": mean_loss, "val/token_acc": token_acc, "val/exact_acc": exact_acc},
                  step=args.step if args.step is not None else 0)
        wandb.finish()

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
