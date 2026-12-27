from __future__ import annotations

import argparse
import json
import os
import random
import secrets
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from gmcf_model import GMCFNet


STATIONS = np.array(
    [
        [220, 220],
        [220, 260],
        [220, 290],
        [240, 200],
        [240, 290],
        [260, 220],
        [260, 290],
        [290, 220],
        [290, 260],
        [290, 290],
    ],
    dtype=np.float64,
)
SNR_VALUES = np.arange(-10.0, 7.0, 1.0, dtype=np.float32)
STATION_COUNTS = (10, 6, 5, 4)
N_MAX, M, K = 10, 16, 3
SNAPSHOTS = 300
REGION_MIN = 240.0
BLOCK_SIDE = 5.0
N_BLOCKS = 64
VARIANTS_PER_SCENE = len(SNR_VALUES) * len(STATION_COUNTS)
N_SCENES = 41664
SPLIT_SIZES = {"train": 33332, "val": 4166, "test": 4166}
_BLOCK_TRIPLES = np.asarray(list(combinations(range(N_BLOCKS), K)), dtype=np.int16)


class OnlineGMCF(Dataset):
    def __init__(
        self,
        split: str,
        seed: int,
        snapshots: int = SNAPSHOTS,
        max_rows: int | None = None,
    ):
        if split not in SPLIT_SIZES:
            raise ValueError(f"unknown split: {split}")
        self.split = split
        self.seed = int(seed)
        self.snapshots = int(snapshots)
        self.epoch = 0
        self.full_length = SPLIT_SIZES[split] * VARIANTS_PER_SCENE
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, 0x47524346]))
        order = rng.permutation(N_SCENES)
        n_val = SPLIT_SIZES["val"]
        n_test = SPLIT_SIZES["test"]
        if split == "val":
            groups = order[:n_val]
        elif split == "test":
            groups = order[n_val : n_val + n_test]
        else:
            groups = order[n_val + n_test :]
        self.groups = np.sort(groups.astype(np.int64))
        self.length = self.full_length if max_rows is None else min(int(max_rows), self.full_length)
        if self.length <= 0:
            raise ValueError("max_rows must be positive")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        spec = index % VARIANTS_PER_SCENE
        scene_index = int(self.groups[index // VARIANTS_PER_SCENE])
        snr_index, count_index = divmod(spec, len(STATION_COUNTS))
        snr_db = float(SNR_VALUES[snr_index])
        n_stations = int(STATION_COUNTS[count_index])
        row_id = (scene_index * len(SNR_VALUES) + snr_index) * len(STATION_COUNTS) + count_index
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, 0x4F4E4C494E45, row_id])
        )

        blocks = _BLOCK_TRIPLES[scene_index]
        offsets = rng.uniform(0.0, BLOCK_SIDE, size=(K, 2))
        points = np.empty((K, 2), dtype=np.float64)
        points[:, 0] = REGION_MIN + BLOCK_SIDE * (blocks % 8) + offsets[:, 0]
        points[:, 1] = REGION_MIN + BLOCK_SIDE * (blocks // 8) + offsets[:, 1]
        points = points[np.lexsort((points[:, 1], points[:, 0]))]

        active = np.sort(rng.choice(N_MAX, n_stations, replace=False))
        stations = STATIONS[active]
        theta = np.arctan2(
            points[:, None, 1] - stations[None, :, 1],
            points[:, None, 0] - stations[None, :, 0],
        )
        steering = np.exp(
            -1j
            * 2.0
            * np.pi
            * 0.5
            * np.arange(M)[None, :, None]
            * np.sin(theta).T[:, None, :]
        )
        signals = steering @ (
            rng.standard_normal((K, self.snapshots))
            + 1j * rng.standard_normal((K, self.snapshots))
        ) / np.sqrt(2.0)
        signal_power = np.mean(np.abs(signals) ** 2, axis=(1, 2))
        noise_power = signal_power / (10.0 ** (snr_db / 10.0))
        noise = np.sqrt(noise_power[:, None, None] / 2.0) * (
            rng.standard_normal(signals.shape) + 1j * rng.standard_normal(signals.shape)
        )
        received = signals + noise
        covariance = received @ received.conj().transpose(0, 2, 1) / self.snapshots

        tensor = np.zeros((3 * N_MAX, M, M), dtype=np.float32)
        for local, slot in enumerate(active):
            r = covariance[local]
            norm = max(float(np.linalg.norm(r, "fro")), 1e-9)
            tensor[3 * slot] = r.real / norm
            tensor[3 * slot + 1] = r.imag / norm
            tensor[3 * slot + 2] = np.angle(r)

        target = ((points - 260.0) / 20.0).reshape(-1).astype(np.float32)
        aoa = np.zeros((N_MAX, K), dtype=np.float32)
        aoa[active] = theta.T.astype(np.float32)
        mask = np.zeros(N_MAX, dtype=np.float32)
        mask[active] = 1.0
        return (
            torch.from_numpy(tensor.astype(np.float16)),
            torch.from_numpy(target),
            torch.from_numpy(aoa),
            torch.from_numpy(mask),
        )


class EpochSampler(Sampler[int]):
    def __init__(self, size: int, seed: int, rank: int = 0, world_size: int = 1):
        self.size = int(size)
        self.seed = int(seed)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, 0x5348554646, self.epoch])
        )
        order = rng.permutation(self.size)
        if self.world_size > 1:
            usable = (self.size // self.world_size) * self.world_size
            order = order[:usable].reshape(self.world_size, -1)[self.rank]
        return iter(order.astype(np.int64).tolist())

    def __len__(self) -> int:
        return self.size // self.world_size if self.world_size > 1 else self.size


def aoa_loss(pred_norm, target_aoa, mask, stations):
    pred = pred_norm.view(-1, K, 2) * 20.0 + 260.0
    dx = pred[:, :, 0].unsqueeze(-1) - stations[None, None, :, 0]
    dy = pred[:, :, 1].unsqueeze(-1) - stations[None, None, :, 1]
    pred_angle = torch.atan2(dy, dx)
    target = target_aoa.transpose(1, 2)
    m = mask.unsqueeze(1).to(pred_angle.dtype)
    distance = (1.0 - torch.cos(pred_angle - target)) * m
    return distance.sum() / (m.sum() * K).clamp_min(1.0)


def dist_info():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return rank, world_size, local_rank


def make_loader(dataset, batch_size, sampler, workers, device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
    )


_progress_last_len = 0


def _clock(seconds):
    hours, rest = divmod(max(0, int(seconds)), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def show_progress(tag, step, total, started, detail=""):
    global _progress_last_len
    elapsed = time.time() - started
    rate = step / max(elapsed, 1e-9)
    eta = (total - step) / max(rate, 1e-9)
    filled = min(24, int(24 * step / total))
    line = (
        f"{tag} {step}/{total} [{'#' * filled}{'-' * (24 - filled)}] "
        f"{100 * step / total:5.1f}% elapsed {_clock(elapsed)} eta {_clock(eta)}"
    )
    if detail:
        line += f" | {detail}"
    if sys.stdout.isatty():
        padded = line.ljust(_progress_last_len)
        sys.stdout.write("\r" + padded)
        if step == total:
            sys.stdout.write("\n")
            _progress_last_len = 0
        else:
            _progress_last_len = len(line)
    else:
        print(line, flush=True)
    sys.stdout.flush()


@torch.no_grad()
def validate(model, loader, device, stations, amp, show=False, tag="val"):
    model.eval()
    totals = [0.0, 0.0, 0]
    total_steps = len(loader)
    report_every = max(1, total_steps // (1000 if sys.stdout.isatty() else 100))
    started = time.time()
    for step, (x, y, target_aoa, mask) in enumerate(loader, 1):
        x = x.to(device, non_blocking=True)
        if not amp:
            x = x.float()
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        target_aoa = target_aoa.to(device, non_blocking=True)
        batch = len(x)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            pred = model(x)
            coord = float(F.mse_loss(pred, y))
            angle = float(aoa_loss(pred.float(), target_aoa, mask, stations))
        totals[0] += coord * batch
        totals[1] += angle * batch
        totals[2] += batch
        if show and (step % report_every == 0 or step == total_steps):
            show_progress(
                tag,
                step,
                total_steps,
                started,
                f"coord={totals[0] / totals[2]:.4f} aoa={totals[1] / totals[2]:.4f}",
            )
    values = torch.tensor(totals, dtype=torch.float64, device=device)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(values)
    return float(values[0] / values[2]), float(values[1] / values[2])


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("runs/gmcf_online"))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--snapshots", type=int, default=SNAPSHOTS)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--grad-clip", type=float, default=None)
    parser.add_argument("--num-workers", "--workers", dest="num_workers", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--single-gpu", action="store_true")
    parser.add_argument("--max-train-rows", type=int, default=None)
    parser.add_argument("--max-val-rows", type=int, default=None)
    parser.add_argument("--resume", type=Path, nargs="?", const=Path("auto"), default=None)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--amp", dest="amp", action="store_true", default=None)
    parser.add_argument("--no-amp", dest="amp", action="store_false")
    return parser


def relaunch_default_ddp(args) -> None:
    if args.single_gpu or args.device == "cpu":
        return
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        return
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        return
    print("2 CUDA GPUs detected: launching DDP with one process per GPU.", flush=True)
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        str(Path(__file__).resolve()),
        *sys.argv[1:],
    ]
    raise SystemExit(subprocess.run(command, check=False).returncode)


def resolve_resume(requested, output_dir):
    if requested is None:
        return None
    if str(requested).lower() == "auto":
        candidates = [output_dir / "best.pt", output_dir / "last.pt"]
        for path in candidates:
            if path.is_file():
                return path
        return None
    if requested.is_dir():
        for name in ("best.pt", "last.pt"):
            path = requested / name
            if path.is_file():
                return path
        raise FileNotFoundError(f"no best.pt or last.pt in {requested}")
    if requested.is_file():
        return requested
    if requested.name == "best.pt" and requested.with_name("last.pt").is_file():
        return requested.with_name("last.pt")
    raise FileNotFoundError(str(requested))


def main():
    args = build_parser().parse_args()
    if args.fresh and args.resume is not None:
        raise ValueError("--fresh cannot be combined with --resume")
    relaunch_default_ddp(args)
    rank, world_size, local_rank = dist_info()
    if args.device == "auto":
        device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda":
            device = torch.device("cuda", local_rank)
    if world_size > 1:
        if device.type == "cuda":
            torch.cuda.set_device(device)
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    is_main = rank == 0

    resume_payload = None
    requested_resume = None if args.fresh else (args.resume if args.resume is not None else Path("auto"))
    if requested_resume is not None:
        args.resume = resolve_resume(requested_resume, args.output_dir)
        if args.resume is None:
            if is_main:
                print("resume: no checkpoint found, starting fresh", flush=True)
            requested_resume = None
        elif requested_resume == Path("auto"):
            if is_main:
                print(f"resume: using {args.resume}", flush=True)
        elif args.resume != requested_resume and is_main:
            print(f"resume: {requested_resume} not available, using {args.resume}", flush=True)
    if requested_resume is not None:
        resume_payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        if args.seed is not None and int(args.seed) != int(resume_payload["seed"]):
            raise ValueError("--seed does not match the seed stored in --resume")
        args.seed = int(resume_payload["seed"])
    elif args.seed is None:
        if is_main:
            args.seed = secrets.randbits(31)
        if world_size > 1:
            chosen = [args.seed if is_main else None]
            dist.broadcast_object_list(chosen, src=0)
            args.seed = int(chosen[0])
    args.seed = int(args.seed)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.batch_size % world_size:
        raise ValueError("global batch size must be divisible by the number of processes")
    local_batch = args.batch_size // world_size
    use_amp = (device.type == "cuda") if args.amp is None else bool(args.amp and device.type == "cuda")
    if is_main:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"rank={rank} local_rank={local_rank} world_size={world_size} "
        f"seed={args.seed} device={device} amp={use_amp}",
        flush=True,
    )

    train_set = OnlineGMCF("train", args.seed, args.snapshots, args.max_train_rows)
    val_set = OnlineGMCF("val", args.seed, args.snapshots, args.max_val_rows)
    train_sampler = EpochSampler(len(train_set), args.seed, rank, world_size)
    val_sampler = EpochSampler(len(val_set), args.seed, rank, world_size)
    train_loader = make_loader(train_set, local_batch, train_sampler, args.num_workers, device)
    val_loader = make_loader(val_set, local_batch, val_sampler, args.num_workers, device)

    base_model = GMCFNet().to(device)
    stations = torch.tensor(STATIONS, dtype=torch.float32, device=device)
    log_variance = nn.Parameter(torch.zeros(2, device=device))
    optimizer = torch.optim.AdamW(
        [*base_model.parameters(), log_variance],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    start_epoch = 0
    stage = "joint"
    best_aoa = float("inf")
    best_val_coord = float("inf")
    best_epoch = -1
    stale = 0
    if resume_payload is not None:
        base_model.load_state_dict(resume_payload["model"], strict=True)
        optimizer.load_state_dict(resume_payload["optimizer"])
        log_variance.data.copy_(resume_payload["log_variance"].to(device))
        if resume_payload.get("scaler"):
            scaler.load_state_dict(resume_payload["scaler"])
        start_epoch = int(resume_payload["epoch"]) + 1
        stage = str(resume_payload["stage"])
        best_aoa = float(resume_payload["best_aoa"])
        best_val_coord = float(resume_payload.get("best_val_coord", float("inf")))
        best_epoch = int(resume_payload.get("best_epoch", -1))
        stale = int(resume_payload["stale"])
        if stage == "refine":
            log_variance.requires_grad_(False)
            for group in optimizer.param_groups:
                group["lr"] = args.lr * 0.1
        del resume_payload
    model = base_model
    if world_size > 1:
        model = nn.parallel.DistributedDataParallel(
            base_model,
            device_ids=[device.index] if device.type == "cuda" else None,
        )

    config = vars(args).copy()
    config["output_dir"] = str(args.output_dir)
    config["resume"] = str(args.resume) if args.resume else None
    run_meta = {
        "model": "GMCF-Net",
        "config": config,
        "seed": args.seed,
        "params": sum(p.numel() for p in base_model.parameters()),
        "world_size": world_size,
        "device": str(device),
        "amp": use_amp,
        "rows_per_epoch": {"train": len(train_set), "val": len(val_set)},
        "nominal_dataset": {
            "total": N_SCENES * VARIANTS_PER_SCENE,
            "train": SPLIT_SIZES["train"] * VARIANTS_PER_SCENE,
            "val": SPLIT_SIZES["val"] * VARIANTS_PER_SCENE,
            "test": SPLIT_SIZES["test"] * VARIANTS_PER_SCENE,
        },
    }
    history = []
    history_path = args.output_dir / "history.json"
    if is_main:
        (args.output_dir / "run.json").write_text(
            json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if history_path.exists():
            history = json.loads(history_path.read_text(encoding="utf-8")).get("history", [])
            if start_epoch > 0:
                history = [row for row in history if int(row["epoch"]) <= start_epoch]
        print(
            f"GMCF-Net params={run_meta['params']:,} train_rows={len(train_set):,} "
            f"val_rows={len(val_set):,}",
            flush=True,
        )
        if start_epoch >= args.epochs:
            print("nothing to do: checkpoint already reached --epochs", flush=True)

    started = time.time()
    for epoch in range(start_epoch, args.epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        epoch_start = time.time()
        sums = [0.0, 0.0, 0.0, 0]
        active_stage = stage
        total_steps = len(train_loader)
        report_every = max(1, total_steps // (1000 if sys.stdout.isatty() else 100))
        for step, (x, y, target_aoa, mask) in enumerate(train_loader, 1):
            x = x.to(device, non_blocking=True)
            if not use_amp:
                x = x.float()
            y = y.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            target_aoa = target_aoa.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                pred = model(x)
                coord = F.mse_loss(pred, y)
                if active_stage == "joint":
                    angle = aoa_loss(pred.float(), target_aoa, mask, stations)
                    loss = 0.5 * (
                        torch.exp(-log_variance[0]) * coord + log_variance[0]
                    ) + 0.5 * (
                        torch.exp(-log_variance[1]) * angle + log_variance[1]
                    )
                else:
                    angle = torch.zeros((), device=device)
                    loss = coord
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            if active_stage == "joint" and world_size > 1 and log_variance.grad is not None:
                dist.all_reduce(log_variance.grad)
                log_variance.grad.div_(world_size)
            params = [p for p in model.parameters() if p.grad is not None]
            if active_stage == "joint" and log_variance.grad is not None:
                params.append(log_variance)
            if args.grad_clip is not None:
                nn.utils.clip_grad_norm_(params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            b = len(x)
            sums[0] += float(loss.detach()) * b
            sums[1] += float(coord.detach()) * b
            sums[2] += float(angle.detach()) * b
            sums[3] += b
            if is_main and (step % report_every == 0 or step == total_steps):
                show_progress(
                    f"train {epoch + 1:03d}/{args.epochs} {active_stage}",
                    step,
                    total_steps,
                    epoch_start,
                    f"loss={sums[0] / sums[3]:.4f} coord={sums[1] / sums[3]:.4f} "
                    f"aoa={sums[2] / sums[3]:.4f} lr={optimizer.param_groups[0]['lr']:.1e}",
                )

        val_coord, val_angle = validate(
            base_model,
            val_loader,
            device,
            stations,
            use_amp,
            show=is_main,
            tag=f"val   {epoch + 1:03d}/{args.epochs}",
        )
        switched = False
        if active_stage == "joint":
            if val_angle < best_aoa - 1e-7:
                best_aoa = val_angle
                stale = 0
            else:
                stale += 1
            if stale >= args.patience:
                stage = "refine"
                switched = True
                log_variance.requires_grad_(False)
                for group in optimizer.param_groups:
                    group["lr"] = args.lr * 0.1
        improved = val_coord < best_val_coord
        if improved:
            best_val_coord = val_coord
            best_epoch = epoch
        row = {
            "epoch": epoch + 1,
            "stage": active_stage,
            "train_loss": sums[0] / max(sums[3], 1),
            "train_coord": sums[1] / max(sums[3], 1),
            "train_aoa": sums[2] / max(sums[3], 1),
            "val_coord": val_coord,
            "val_aoa": val_angle,
            "best_aoa": best_aoa,
            "best_val_coord": best_val_coord,
            "best_epoch": best_epoch + 1 if best_epoch >= 0 else None,
            "is_best": improved,
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - epoch_start,
            "switched_after_epoch": switched,
        }
        history.append(row)
        if is_main:
            suffix = (" *best" if improved else "") + (" -> refine" if switched else "")
            print(
                f"epoch {epoch + 1:03d} {active_stage:6s} loss={row['train_loss']:.5f} "
                f"val_coord={val_coord:.5f} val_aoa={val_angle:.5f} "
                f"lr={row['lr']:.1e} {row['seconds']:.1f}s"
                + suffix,
                flush=True,
            )
        save_now = ((epoch + 1) % args.save_every == 0) or (epoch + 1 == args.epochs)
        if is_main and (save_now or improved):
            raw_state = base_model.state_dict()
            payload = {
                "model_name": "GMCF-Net",
                "station_order": "paper",
                "model": raw_state,
                "optimizer": optimizer.state_dict(),
                "log_variance": log_variance.detach().cpu(),
                "scaler": scaler.state_dict() if use_amp else None,
                "epoch": epoch,
                "stage": stage,
                "best_aoa": best_aoa,
                "best_val_coord": best_val_coord,
                "best_epoch": best_epoch,
                "stale": stale,
                "seed": args.seed,
                "config": config,
            }
            if improved:
                torch.save(payload, args.output_dir / "best.pt")
            if save_now:
                torch.save(payload, args.output_dir / "last.pt")
                torch.save(
                    {
                        "model_name": "GMCF-Net",
                        "station_order": "paper",
                        "model": raw_state,
                        "epoch": epoch + 1,
                        "stage": stage,
                        "seed": args.seed,
                    },
                    args.output_dir / "gmcfnet.pt",
                )
            history_path.write_text(
                json.dumps({"model": "GMCF-Net", "history": history}, indent=2), encoding="utf-8"
            )

    if is_main:
        result = {
            "model": "GMCF-Net",
            "seed": args.seed,
            "epochs_completed": len([r for r in history if r["epoch"] <= args.epochs]),
            "final_stage": stage,
            "best_val_aoa": best_aoa,
            "best_val_coord": best_val_coord,
            "best_epoch": best_epoch + 1 if best_epoch >= 0 else None,
            "best_checkpoint": str(args.output_dir / "best.pt"),
            "wall_seconds": time.time() - started,
            "checkpoint": str(args.output_dir / "gmcfnet.pt"),
        }
        (args.output_dir / "result.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
