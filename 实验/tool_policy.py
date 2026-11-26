"""Two-step tool policy. CPU / standard library only. No model or external service."""
import argparse
import json
import math
import random


BATCH = 16
LR = 0.15
BASELINE = 0.5


def probability(z):
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


def episode(params, rng, cost):
    target = rng.randrange(2)  # evaluator knows the answer; policy sees it only via the tool
    ask_p = probability(params['ask'])
    ask = int(rng.random() < ask_p)
    obs = str(target) if ask else '?'
    answer_p = probability(params[obs])
    answer = int(rng.random() < answer_p)
    ret = int(answer == target) - cost * ask
    # Gradients of log pi for both policy choices, not for the tool's observation.
    scores = [('ask', ask - ask_p), (obs, answer - answer_p)]
    return ret, scores


def train(steps, seed, cost):
    rng = random.Random(seed)
    params = dict.fromkeys(('ask', '0', '1', '?'), 0.0)
    for _ in range(steps):
        gradient = dict.fromkeys(params, 0.0)
        for _ in range(BATCH):
            ret, scores = episode(params, rng, cost)
            for key, score in scores:
                gradient[key] += (ret - BASELINE) * score
        for key in params:
            params[key] += LR * gradient[key] / BATCH
    return params


def evaluate(params, cost, hide_observation=False):
    # Exact expectation over balanced targets and both decisions, not sampled success.
    ask_p = probability(params['ask'])
    if hide_observation:
        correct_when_asking = 0.5  # '?' has the same distribution for both targets
    else:
        correct_when_asking = (1 - probability(params['0']) + probability(params['1'])) / 2
    success = (1 - ask_p) * 0.5 + ask_p * correct_when_asking
    return dict(call_rate=ask_p, expected_success=success, expected_return=success - cost * ask_p)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--steps', type=int, default=600)
    cli.add_argument('--seed', type=int, default=7)
    cli.add_argument('--cost', type=float, default=0.1)
    args = cli.parse_args()
    if args.steps < 0 or not 0 <= args.cost <= 1:
        cli.error('use steps >= 0 and 0 <= cost <= 1')
    params = train(args.steps, args.seed, args.cost)
    report = dict(steps=args.steps, seed=args.seed, cost=args.cost,
                  p_answer_one={s: probability(params[s]) for s in ('0', '1', '?')},
                  normal=evaluate(params, args.cost),
                  hidden=evaluate(params, args.cost, hide_observation=True))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
