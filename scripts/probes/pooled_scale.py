"""Scaling students (docs/LLADA_ONLY_PLAN.md, 5k and 10k): per-size paired bootstrap of (B 2k + general data) - reference,
and the pooled test over sizes: per test item, the mean over sizes of (mix - reference), resampled by item.
  ~/.conda/envs/future-dllm/bin/python scripts/probes/pooled_scale.py [--ref b|gold]
Reference: b = B only of the same size (default); gold = the same number of real GSM8K train problems
(scripts/make_gold_sets.py, 2026-12-17). Uses every size from 3k to 10k whose two students both have lm-eval samples.
Score: lm-eval regex_acc, seed 43."""
import json, glob, sys
import numpy as np
R = '/workspace/domain/domain_speficific/results/student'


def load(n):
    f = sorted(glob.glob(f'{R}/{n}/gsm8k/len1024/out/*/samples_*.jsonl'))
    if not f:
        return None
    return np.array([r['regex_acc'] for r in sorted((json.loads(l) for l in open(f[-1])), key=lambda r: r['doc_id'])], float)


rng = np.random.default_rng(0)
B = 10000


def boot(d):
    bs = d[rng.integers(0, len(d), (B, len(d)))].mean(1) * 100
    return f'{d.mean() * 100:+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] P>0 {(bs > 0).mean():.3f}'


REF = sys.argv[sys.argv.index('--ref') + 1] if '--ref' in sys.argv else 'b'
assert REF in ('b', 'gold'), REF
ref = (lambda k: f'aug{k}k_b{k}k_gsm8k_n{k}000_s43') if REF == 'b' else (lambda k: f'gold_gsm8k_n{k}000_s43')
D = {}
for k in range(3, 11):
    xm, xb = load(f'aug{k}k_b2kh{k - 2}k_gsm8k_n{k}000_s43'), load(ref(k))
    if xm is None or xb is None:
        continue
    D[k] = xm - xb
    print(f'{k}k: mix {xm.mean() * 100:.2f}  {REF} {xb.mean() * 100:.2f}  mix - {REF} {boot(D[k])}')
if len(D) < 2:
    sys.exit()
ks = sorted(D)
for hi in ks[2:]:
    sub = [k for k in ks if k <= hi]
    print(f'pooled {sub[0]}k-{hi}k: {boot(np.mean([D[k] for k in sub], 0))}')
C = np.corrcoef([D[k] for k in ks])
print('correlation of per-item differences between sizes:', np.round(C[np.triu_indices(len(ks), 1)], 3))
