"""Real pinned scorer + a hand-checkable non-normalized GRPO contract fixture."""
import argparse
import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCORER_FILE = ROOT / 'third_party' / 'verl' / 'gsm8k.py'
SPEC = importlib.util.spec_from_file_location('course_verl_gsm8k', SCORER_FILE)
SCORER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCORER)
# (uid, completion supplied to scorer, string-valued target); rows are interleaved.
ROWS = [('A', '#### 4', '4'), ('B', '#### 6', '5'),
        ('A', 'answer: 4', '4'), ('B', '#### 9', '5')]
MASKS = [[1, 0, 1, 0] for _ in ROWS]  # model, tool, model, padding


def oracle(uids, scores, masks):
    """Course arithmetic, NOT upstream GRPO. Only groups of size >=2, no std scaling."""
    if not (len(uids) == len(scores) == len(masks)):
        raise ValueError('batch sizes differ')
    by_uid = {uid: [v for key, v in zip(uids, scores) if key == uid] for uid in set(uids)}
    if any(len(values) < 2 for values in by_uid.values()):
        raise ValueError('singleton groups are outside this classroom oracle')
    means = {k: sum(v) / len(v) for k, v in by_uid.items()}
    return [[(score - means[uid]) * m for m in mask]
            for uid, score, mask in zip(uids, scores, masks)]


def check_framework(scores, expected):
    """Optional: run inside an actual editable checkout of pinned verl with torch."""
    import subprocess
    import numpy as np
    import torch
    from verl.trainer.ppo import core_algos

    sha = subprocess.check_output(['git', '-C', str(Path(core_algos.__file__).parent),
                                   'rev-parse', 'HEAD'], text=True).strip()
    if sha != 'd62da4950573d7a4b7ef2362337952e7ab59e78d':
        raise RuntimeError('Use the pinned editable verl checkout, not another installation.')
    # One terminal score at the final nonpadding token of our artificial batch.
    rewards = torch.zeros((len(scores), 4))
    rewards[:, 2] = torch.tensor(scores, dtype=torch.float32)
    adv, _ = core_algos.compute_grpo_outcome_advantage(
        rewards, torch.tensor(MASKS), np.array([r[0] for r in ROWS]),
        norm_adv_by_std_in_grpo=False)
    torch.testing.assert_close(adv, torch.tensor(expected, dtype=adv.dtype))
    print('Upstream GRPO CPU tensor matches the course oracle.')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--method', choices=['strict', 'flexible'], default='strict')
    cli.add_argument('--verl', action='store_true', help='also call a full, pinned verl installation')
    args = cli.parse_args()
    scores = [SCORER.compute_score(text, target, method=args.method) for _, text, target in ROWS]
    expected = oracle([r[0] for r in ROWS], scores, MASKS)
    for (uid, text, _), score, adv in zip(ROWS, scores, expected):
        print(f'{uid}: {text!r:14} score={score} advantage={adv}')
    if args.verl:
        check_framework(scores, expected)


if __name__ == '__main__':
    main()
