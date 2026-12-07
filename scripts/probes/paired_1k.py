"""1k students: paired bootstrap against the first set (items paired, seeds resampled), format stats,
per-step-bucket accuracy.
  python scripts/probes/paired_1k.py naivelladanaive naivelladab2 gold --seeds 43
Score (2026-12-04): lm-eval's own per-sample regex_acc (samples_*.jsonl, no second model). --metric llm uses PANGEA's
LLM answer parser instead (parsed_*.jsonl from pangea_parse.py, Qwen2.5-7B; the main score before 2026-12-04)."""
import json, glob, re, sys
import numpy as np
ROOT = '/workspace/domain/domain_speficific/results/student'


def load(name):
    pat = 'parsed_*.jsonl' if METRIC == 'llm' else 'samples_*.jsonl'
    fs = sorted(glob.glob(f'{ROOT}/{name}/gsm8k/len1024/out/*/{pat}'))
    if not fs:
        return None
    rows = sorted((json.loads(l) for l in open(fs[-1])), key=lambda r: r['doc_id'])
    if METRIC != 'llm':
        rows = [{'correct': r['regex_acc'], 'generation': r['resps'][0][0]} for r in rows]
    return rows


args = sys.argv[1:]


def opt(flag, default):
    global args
    if flag not in args:
        return default
    i = args.index(flag)
    val = args[i + 1]
    args = args[:i] + args[i + 2:]
    return val


SEEDS = tuple(int(s) for s in opt('--seeds', '42,43,44').split(','))  # --seeds 43: one student per set (default since 2026-12-04)
METRIC = opt('--metric', 'regex')
assert METRIC in ('regex', 'llm'), METRIC
print(f'score: {"lm-eval regex_acc" if METRIC == "regex" else "LLM answer parser (pangea_parse)"}')
names = args or ['naive', 'naivebc1', 'gold', 'evol', 'skel']
S = len(SEEDS)
C, G = {}, {}
for m in names:
    # 'gold', a method tag (aug1k_<tag>_...), or a full student name with {s} for the seed (e.g. S1_seed100_gsm8k_s{s})
    rs = [load(m.format(s=s) if '{s}' in m else f'gold_gsm8k_n1000_s{s}' if m == 'gold' else f'aug1k_{m}_gsm8k_n1000_s{s}')
          for s in SEEDS]
    if any(r is None for r in rs):
        print('missing', m, [r is None for r in rs]); continue
    C[m] = np.array([[r['correct'] for r in rr] for rr in rs], float)
    G[m] = [[r['generation'] for r in rr] for rr in rs]
N = next(iter(C.values())).shape[1]
print('| set | ' + ' | '.join(f's{s}' for s in SEEDS) + ' | mean ± sd | hit 1024 tok (no answer) | "The answer is" | median gen words |')
print('|---|' + '---|' * (S + 4))
for m in C:
    a = C[m].mean(1) * 100
    gens = [g for gg in G[m] for g in gg]
    words = [len(g.split()) for g in gens]
    ans = np.mean([bool(re.search(r'(?i)the answer is', g)) for g in gens])
    long = np.mean([w > 600 and not re.search(r'(?i)the answer is', g) for g, w in zip(gens, words)])
    sd = f' ± {a.std(ddof=1):.2f}' if S > 1 else ''
    print(f'| {m} | ' + ' | '.join(f'{x:.2f}' for x in a) + f' | {a.mean():.2f}{sd} | {long:.3f} | {ans:.3f} | {int(np.median(words))} |')
rng = np.random.default_rng(0)


def boot(a, b, B=20000):
    d = np.empty(B)
    for k in range(B):
        it = rng.integers(0, N, N)
        d[k] = C[a][rng.integers(0, S, S)][:, it].mean() - C[b][rng.integers(0, S, S)][:, it].mean()
    d *= 100
    return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), (d > 0).mean()


print('\npaired bootstrap (items paired, seeds resampled), diff in points [95% CI], P(diff>0)')
base = names[0]  # the first name is the reference (default 'naive')
for m in C:
    if m != base:
        mu, lo, hi, p = boot(m, base)
        print(f'  {m} - {base}: {mu:+.2f} [{lo:+.2f}, {hi:+.2f}]  P>0 {p:.3f}')

# per step bucket (gold solution steps, from the eval samples)
f = sorted(glob.glob(f'{ROOT}/aug1k_naive_gsm8k_n1000_s42/gsm8k/len1024/out/*/samples_*.jsonl'))[-1]
samp = sorted((json.loads(l) for l in open(f)), key=lambda r: r['doc_id'])
steps = np.clip(np.array([len(re.findall(r'<<', r['doc']['response'])) for r in samp]), 2, 6)
lab = {2: '<=2', 3: '3', 4: '4', 5: '5', 6: '>=6'}
print('\nacc by gold step count')
print('| set | ' + ' | '.join(f'{lab[k]} (n={int((steps == k).sum())})' for k in range(2, 7)) + ' |')
print('|---|' + '---|' * 5)
for m in C:
    print(f'| {m} | ' + ' | '.join(f'{C[m][:, steps == k].mean() * 100:.1f}' for k in range(2, 7)) + ' |')
