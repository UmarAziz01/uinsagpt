"""K-fold hyperparameter search untuk QLoRA UINSAGPT v3 (CLI).

Contoh di Colab:

    python scripts/kfold_search.py --folds 5 --trials 8 --objective quality
    python scripts/kfold_search.py --folds 3 --trials 4 --objective val_loss \
        --gen-samples 8 --patience 1

Hasil (tabel per percobaan, konfigurasi terbaik, adapter terbaik) ditulis ke
``results/hparam_search/<timestamp>/``.
"""

import argparse
import io
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from src import config as C  # noqa: E402
from src.kfold import DEFAULT_SPACE, print_summary, run_kfold_search  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='K-fold hyperparameter search UINSAGPT v3')
    ap.add_argument('--folds', type=int, default=5, help='jumlah lipatan K')
    ap.add_argument('--trials', type=int, default=8, help='jumlah konfigurasi yang diuji')
    ap.add_argument('--objective', default='quality',
                    choices=['quality', 'val_loss', 'composite'],
                    help='objektif pencarian: kualitas gabungan, loss, atau kombinasi')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--patience', type=int, default=2,
                    help='early stopping: berapa evaluasi tanpa perbaikan')
    ap.add_argument('--gen-samples', type=int, default=12,
                    help='jumlah soal eval untuk metrik generation tiap lipatan')
    ap.add_argument('--max-new-tokens', type=int, default=160)
    ap.add_argument('--num-beams', type=int, default=1,
                    help='1 = greedy (hemat VRAM, disarankan untuk search)')
    ap.add_argument('--epochs', type=int, default=None,
                    help='kunci jumlah epoch (bulat) ruang pencarian')
    ap.add_argument('--batch-size', type=int, default=None)
    ap.add_argument('--grad-accum', type=int, default=None)
    ap.add_argument('--max-seq', type=int, default=None)
    ap.add_argument('--device', default=None)
    ap.add_argument('--out-dir', default=None)
    ap.add_argument('--time-budget-min', type=float, default=None,
                    help='berhenti setelah batas waktu (menit)')
    ap.add_argument('--space', default=None,
                    help='JSON berisi ruang pencarian custom, mis. '
                         '\'{"learning_rate": [1e-4, 2e-4], "lora_r": [8, 16]}\'')
    args = ap.parse_args()

    space = None
    if args.space:
        space = json.loads(args.space)
        space = {k: list(v) for k, v in space.items()}
    else:
        space = dict(DEFAULT_SPACE)

    result = run_kfold_search(
        space=space, n_trials=args.trials, n_splits=args.folds, seed=args.seed,
        objective=args.objective, epochs=args.epochs, batch_size=args.batch_size,
        grad_accum=args.grad_accum, max_seq=args.max_seq,
        gen_samples=args.gen_samples, patience=args.patience, device=args.device,
        out_dir=args.out_dir, max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams, time_budget_min=args.time_budget_min)

    print_summary(result)
    out = Path(result['out_dir'])
    print('\nBerkas hasil: %s' % out)
    for f in sorted(out.iterdir()):
        print('  -', f.name)


if __name__ == '__main__':
    main()
