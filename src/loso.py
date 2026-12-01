"""
src/loso.py
===========
The honest accuracy for a new person: hold out each team member in turn (s01-s04), train
on everyone else, test on that member, then average the four. It is the same method as the
report's 80.5% (experiments/tta_2026-11-28): for each held-out member, five models (seeds
42, 7, 1, 3, 11), each fine-tuned from the ISLR-pretrained LSTM with a freshly augmented copy
of every clip each epoch, early-stopped on 15% of the other clips; then the average of the
five models' probabilities for each clip and its mirrored copy.

  python -m src.loso fold --test s01 --seed 42 --out <dir>   # one run (used by run_all)
  python -m src.loso all --out <dir>                         # all 20 runs, then the summary

run_all() is what retraining calls (src/retrain.run(loso=True)). Only the averages are kept:
the 20 models are thrown away; the live model is still the one trained on everyone.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEAM = ["s01", "s02", "s03", "s04"]
SEEDS = [42, 7, 1, 3, 11]
EPOCHS = 80


def train_fold(test: str, seed: int, out_dir: Path, threads: int = 2, epochs: int = EPOCHS) -> dict:
    """Train without `test`, then save its probabilities for its clips and their mirrored copies."""
    sys.path.insert(0, str(ROOT))
    import tensorflow as tf
    from tensorflow import keras
    from sklearn.model_selection import StratifiedShuffleSplit
    from module1_refinement.model_architectures import build_model
    from src.augmentation import AugmentationPipeline
    from src.landmark_layout import mirror

    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    keras.utils.set_random_seed(seed)
    aug = AugmentationPipeline(tilt_degrees=12, stretch_x_range=(0.85, 1.15), stretch_y_range=(0.9, 1.1),
                               speed_range=(0.6, 1.6))

    class FreshCopies(keras.utils.PyDataset):
        """Each epoch: every original clip plus a newly augmented copy of it."""
        def __init__(self, X, y, bs):
            super().__init__()
            self.X, self.y, self.bs = X, y, bs
            self.on_epoch_end()

        def __len__(self):
            return int(np.ceil(len(self.order) / self.bs))

        def on_epoch_end(self):
            self.order = np.random.permutation(2 * len(self.y))

        def __getitem__(self, i):
            idx = self.order[i * self.bs:(i + 1) * self.bs]
            n = len(self.y)
            xs = [aug(self.X[j - n]) if j >= n else self.X[j] for j in idx]
            return np.stack(xs).astype(np.float32), self.y[idx % n]

    proc = ROOT / "data" / "processed"
    X = np.load(proc / "X.npy").astype(np.float32)
    y = np.load(proc / "y.npy")
    signers = np.load(proc / "signer_ids.npy", allow_pickle=True).astype(str)
    num_classes = json.loads((ROOT / "data" / "vocabulary.json").read_text(encoding="utf-8"))["metadata"]["total_signs"]

    test_idx = np.where(signers == test)[0]
    rest = np.where((signers != test) & (signers != "unknown"))[0]
    tr, va = next(StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=42).split(rest, y[rest]))
    tr, va = rest[tr], rest[va]

    model = build_model("lstm", num_classes=num_classes, sequence_length=X.shape[1], feature_dim=X.shape[2])
    pre = keras.models.load_model(str(ROOT / "models" / "pretrained" / "islr_lstm.h5"))
    for layer in model.layers:
        if layer.name != "output" and layer.get_weights():
            layer.set_weights(pre.get_layer(layer.name).get_weights())
    model.compile(optimizer=keras.optimizers.Adam(5e-4), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=15, restore_best_weights=True, mode="max"),
                 keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-7)]
    started = time.time()
    hist = model.fit(FreshCopies(X[tr], y[tr], 16), validation_data=(X[va], y[va]), epochs=epochs,
                     callbacks=callbacks, verbose=2)
    prob = model.predict(X[test_idx], verbose=0)
    prob_m = model.predict(np.stack([mirror(x) for x in X[test_idx]]).astype(np.float32), verbose=0)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{test}_seed{seed}_probs.npz", prob=prob, prob_mirror=prob_m, true=y[test_idx])
    top1 = float((prob.argmax(1) == y[test_idx]).mean())
    return {"test": test, "seed": seed, "top1_one_model": top1, "epochs": len(hist.history["loss"]),
            "minutes": round((time.time() - started) / 60, 1)}


def summarize(out_dir: Path, signers: Iterable[str] = TEAM, seeds: Iterable[int] = SEEDS) -> dict:
    """Per held-out member and on average: top-1, top-3, precision, recall, F1 (macro) of the
    five-model average with the mirrored copy. Written to out_dir/loso.json too."""
    from sklearn.metrics import precision_recall_fscore_support
    per: Dict[str, dict] = {}
    for s in signers:
        runs = [np.load(out_dir / f"{s}_seed{k}_probs.npz") for k in seeds]
        t = runs[0]["true"]
        p = np.mean([(r["prob"] + r["prob_mirror"]) / 2 for r in runs], 0)
        pred = p.argmax(1)
        P, R, F, _ = precision_recall_fscore_support(t, pred, average="macro", zero_division=0)
        per[s] = {"top1": float((pred == t).mean()), "top3": float((np.argsort(-p, 1)[:, :3] == t[:, None]).any(1).mean()),
                  "P": float(P), "R": float(R), "F1": float(F), "n": int(len(t))}
    mean = {k: float(np.mean([per[s][k] for s in per])) for k in ("top1", "top3", "P", "R", "F1")}
    result = {"signers": per, "mean": mean, "models_per_signer": len(list(seeds)), "mirror": True}
    (out_dir / "loso.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def team_present(signer_ids: Path = ROOT / "data" / "processed" / "signer_ids.npy") -> List[str]:
    present = set(np.load(signer_ids, allow_pickle=True).astype(str).tolist())
    return [s for s in TEAM if s in present]


STILL_RUNNING_EVERY = 300   # s


def run_all(out_dir: Path, signers: Optional[List[str]] = None, seeds=SEEDS, parallel: Optional[int] = None,
            threads: Optional[int] = None) -> Iterator[str]:
    """All held-out runs, `parallel` at a time, as separate processes; yields progress lines,
    then writes out_dir/loso.json. Needs data/processed/ (preprocess.py) first."""
    signers = signers or team_present()
    cpus = os.cpu_count() or 4
    parallel = parallel or int(os.environ.get("ETHSL_LOSO_PARALLEL") or max(1, min(4, cpus // 3)))
    threads = threads or int(os.environ.get("ETHSL_TRAIN_THREADS") or max(1, cpus // parallel))
    jobs = [(s, k) for k in seeds for s in signers]
    out_dir.mkdir(parents=True, exist_ok=True)
    yield (f">>> Testing on each team member in turn: {len(jobs)} training runs, {parallel} at a time "
           f"({', '.join(signers)} x seeds {', '.join(map(str, seeds))})")

    def one(job):
        s, k = job
        log = out_dir / f"{s}_seed{k}.log"
        with open(log, "w") as f:
            code = subprocess.call([sys.executable, "-m", "src.loso", "fold", "--test", s, "--seed", str(k),
                                    "--out", str(out_dir), "--threads", str(threads)],
                                   cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        if code != 0:
            raise RuntimeError(f"Held-out run {s} seed {k} failed (exit {code}); see {log.name}")
        return job

    done, started = 0, time.time()
    with ThreadPoolExecutor(max_workers=parallel) as pool:
        pending = {pool.submit(one, j) for j in jobs}
        while pending:
            # A run can take hours: say so every few minutes, so whoever reads this (the trainer, which
            # also keeps its connection and heartbeat alive with it) knows it is still going.
            finished, pending = wait(pending, timeout=STILL_RUNNING_EVERY, return_when=FIRST_COMPLETED)
            for fut in finished:
                s, k = fut.result()
                done += 1
                yield f">>> Testing on each team member in turn: {done} of {len(jobs)} runs done (last: {s}, seed {k})"
            if not finished:
                yield f"    still training: {done} of {len(jobs)} runs done, {(time.time() - started) / 60:.0f} min so far"
    result = summarize(out_dir, signers, seeds)
    yield (f">>> A new person (average of {', '.join(signers)}): {result['mean']['top1']:.1%} right, "
           f"{result['mean']['top3']:.1%} in the top three")


def main():
    ap = argparse.ArgumentParser(description="Leave-one-team-member-out accuracy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fold")
    f.add_argument("--test", required=True)
    f.add_argument("--seed", type=int, required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--threads", type=int, default=2)
    f.add_argument("--epochs", type=int, default=EPOCHS)
    a = sub.add_parser("all")
    a.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "fold":
        print(json.dumps(train_fold(args.test, args.seed, Path(args.out), args.threads, args.epochs)), flush=True)
    else:
        for line in run_all(Path(args.out)):
            print(line, flush=True)


if __name__ == "__main__":
    main()
