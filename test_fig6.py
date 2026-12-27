from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat
from scipy.optimize import linear_sum_assignment

from gmcf_model import GMCFNet, load_weights


ROOT = Path(__file__).resolve().parent
PAPER_STATIONS = np.array(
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
    dtype=np.float32,
)
SLOT_TO_PAPER = np.array([0, 1, 2, 5, 3, 6, 4, 7, 8, 9])


def fig6_sources(n: int = 100) -> np.ndarray:
    waypoints = [
        [[240.12, 240.18], [240.88, 240.82], [245.14, 240.24], [245.86, 240.86], [250.18, 245.16], [250.92, 245.84]],
        [[245.18, 255.22], [245.88, 255.84], [250.16, 260.20], [250.84, 260.88], [255.22, 260.28], [255.88, 260.92]],
        [[275.86, 275.14], [275.14, 275.88], [270.82, 275.18], [270.12, 275.92], [265.84, 270.26], [265.18, 270.88]],
    ]
    sources = np.zeros((n, 3, 2), dtype=np.float32)
    for source, points in enumerate(waypoints):
        points = np.asarray(points, dtype=np.float32)
        counts = [n // 3] * 3
        for i in range(n - sum(counts)):
            counts[i] += 1
        parts = []
        for segment, count in enumerate(counts):
            p0, p1 = points[2 * segment], points[2 * segment + 1]
            t = np.linspace(0.0, 1.0, count, dtype=np.float32)[:, None]
            parts.append(p0 + (p1 - p0) * t)
        sources[:, source, :] = np.concatenate(parts, axis=0)
    return sources


def received_covariance(points, station, snapshots, snr_db, rng, source=None):
    dx = points[:, 0] - station[0]
    dy = points[:, 1] - station[1]
    theta = np.arctan2(dy, dx)
    element = np.arange(16).reshape(-1, 1)
    phase = -1j * 2.0 * np.pi * 0.5 * element @ np.sin(theta).reshape(1, 3)
    steering = np.exp(phase)
    if source is None:
        source = (rng.randn(3, snapshots) + 1j * rng.randn(3, snapshots)) / np.sqrt(2.0)
    clean = steering @ source
    signal_power = np.mean(np.abs(clean) ** 2)
    noise_power = signal_power / (10.0 ** (snr_db / 10.0))
    noise = np.sqrt(noise_power / 2.0) * (
        rng.randn(16, snapshots) + 1j * rng.randn(16, snapshots)
    )
    received = clean + noise
    return received @ received.conj().T / snapshots


def input_tensor(covariances, active):
    array = np.zeros((30, 16, 16), dtype=np.float32)
    for slot in active:
        r = covariances[int(slot)]
        norm = max(np.linalg.norm(r, "fro"), 1e-9)
        array[3 * slot] = r.real / norm
        array[3 * slot + 1] = r.imag / norm
        array[3 * slot + 2] = np.angle(r)
    return array[None, ...]


def assign(pred, truth):
    cost = np.linalg.norm(truth[:, None, :] - pred[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    matched = np.empty_like(pred)
    matched[rows] = pred[cols]
    return matched


def find_weights(requested):
    if requested is not None:
        path = Path(requested).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"weights file not found: {path}")
        return path.resolve()
    candidates = []
    for base in (ROOT, ROOT.parent, Path.cwd()):
        candidates.extend(
            [
                base / "weights" / "gmcfnet.pt",
                base / "runs" / "gmcf_online" / "best.pt",
                base / "runs" / "gmcf_online" / "gmcfnet.pt",
                base / "best.pt",
            ]
        )
        runs = base / "runs"
        if runs.is_dir():
            candidates.extend(sorted(runs.glob("*/best.pt")))
            candidates.extend(sorted(runs.glob("*/gmcfnet.pt")))
    seen = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if path.is_file():
            return path.resolve()
    searched = "\n".join(f"  {path}" for path in candidates)
    raise FileNotFoundError(f"no weights file found; searched:\n{searched}")


class Fig6Frames:
    def __init__(self, sources, six_slots, seed, snapshots, snr_db, source_mode, slot_to_paper):
        self.sources = sources
        self.six_slots = six_slots
        self.seed = seed
        self.snapshots = snapshots
        self.snr_db = snr_db
        self.source_mode = source_mode
        self.slot_to_paper = slot_to_paper

    def __len__(self):
        return len(self.sources)

    def __getitem__(self, index):
        frame_seed = int(
            np.random.SeedSequence([self.seed, index]).generate_state(1)[0]
        )
        rng = np.random.RandomState(frame_seed)
        source = None
        if self.source_mode == "shared":
            source = (
                rng.randn(3, self.snapshots) + 1j * rng.randn(3, self.snapshots)
            ) / np.sqrt(2.0)
        covariances = [
            received_covariance(
                self.sources[index],
                PAPER_STATIONS[self.slot_to_paper[m]],
                self.snapshots,
                self.snr_db,
                rng,
                source,
            )
            for m in range(10)
        ]
        full = input_tensor(covariances, np.arange(10))[0]
        subset = input_tensor(covariances, self.six_slots[index])[0]
        return torch.from_numpy(full), torch.from_numpy(subset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--snr-db", type=float, default=3.0)
    parser.add_argument("--snapshots", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--source-mode", choices=("shared", "legacy"), default="shared")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", "--workers", dest="workers", type=int, default=32)
    args = parser.parse_args()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available; use --device cpu")

    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    torch.manual_seed(args.seed)
    model = GMCFNet()
    args.weights = find_weights(args.weights)
    print(f"weights: {args.weights}", flush=True)
    load_weights(model, str(args.weights), device)
    slot_to_paper = SLOT_TO_PAPER if model.station_order == "legacy" else np.arange(10)
    sources = fig6_sources(args.frames)
    predicted = np.full((args.frames, 2, 3, 2), np.nan, dtype=np.float32)
    six_ids = np.zeros((args.frames, 6), dtype=np.int16)
    subset_rng = np.random.default_rng(args.seed + 2024)
    six_slots = np.zeros((args.frames, 6), dtype=np.int16)
    for frame in range(args.frames):
        six_slots[frame] = np.sort(subset_rng.choice(10, size=6, replace=False))
        six_ids[frame] = np.sort(slot_to_paper[six_slots[frame]])
    dataset = Fig6Frames(
        sources,
        six_slots,
        args.seed,
        args.snapshots,
        args.snr_db,
        args.source_mode,
        slot_to_paper,
    )
    worker_count = max(1, args.workers)
    started = time.time()

    with ThreadPoolExecutor(max_workers=worker_count) as pool, torch.inference_mode():
        frames = pool.map(dataset.__getitem__, range(args.frames))
        for frame, (full, subset) in enumerate(frames):
            for column, x in enumerate((full.unsqueeze(0), subset.unsqueeze(0))):
                out = model(x.to(device)).squeeze(0).view(3, 2)
                pred = (out * 20.0 + 260.0).float().cpu().numpy()
                predicted[frame, column] = assign(pred, sources[frame])
            if (frame + 1) % 10 == 0 or frame + 1 == args.frames:
                print(f"{frame + 1}/{args.frames}", flush=True)

    errors = predicted - sources[:, None, :, :]
    names = {10: "GMCF-Net_10", 6: "GMCF-Net_6"}
    metrics = {}
    for column, count in enumerate((10, 6)):
        e = errors[:, column]
        metrics[names[count]] = {
            "mae_x": float(np.mean(np.abs(e[..., 0]))),
            "mae_y": float(np.mean(np.abs(e[..., 1]))),
            "rmse_x": float(np.sqrt(np.mean(e[..., 0] ** 2))),
            "rmse_y": float(np.sqrt(np.mean(e[..., 1] ** 2))),
        }

    csv_path = args.out / "fig6_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_index",
                "station_count",
                "source",
                "true_x",
                "true_y",
                "pred_x",
                "pred_y",
                "error_x",
                "error_y",
            ]
        )
        for frame in range(args.frames):
            for column, count in enumerate((10, 6)):
                for source in range(3):
                    tx, ty = sources[frame, source]
                    px, py = predicted[frame, column, source]
                    writer.writerow(
                        [frame + 1, count, source + 1, f"{tx:.6f}", f"{ty:.6f}", f"{px:.6f}", f"{py:.6f}", f"{px - tx:.6f}", f"{py - ty:.6f}"]
                    )

    savemat(
        args.out / "fig6_data.mat",
        {
            "sample_index": np.arange(1, args.frames + 1).reshape(-1, 1),
            "station_counts": np.array([10, 6], dtype=np.int32),
            "truth": sources.astype(np.float64),
            "predicted": predicted.astype(np.float64),
            "station_ids_six": six_ids.astype(np.int32),
        },
        do_compression=True,
    )
    digest = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    summary = {
        "protocol": {
            "frames": args.frames,
            "snr_db": args.snr_db,
            "snapshots": args.snapshots,
            "signal_seed": args.seed,
            "six_station_seed": args.seed + 2024,
            "source_mode": args.source_mode,
            "station_order": model.station_order,
            "workers": args.workers,
            "device": str(device),
            "weights": str(args.weights),
        },
        "weights_sha256": digest,
        "metrics": metrics,
        "runtime_seconds": time.time() - started,
    }
    (args.out / "fig6_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"saved {csv_path}", flush=True)


if __name__ == "__main__":
    main()
