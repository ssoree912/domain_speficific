"""Coverage-guided best-of-k on the B seed canvas (docs/LLADA_ONLY_PLAN.md 10절): the domain-discriminative dims of
LLaDA are a sensor, not a lever (8절), so they are used to *choose* among candidates instead of editing activations.

For each of the 128 probe prompts, k candidates: the existing llada_B2 output (candidate 0) plus K new B runs
(rho 0.85) with another canvas mask pattern and sampling seed each. Selection rules, sequential over prompts with the
chosen set C growing:
  cov    rank(-d_gold) + rank(d_C) in the 44-dim discriminative z-space    (close to real GSM8K, far from what was made)
  covF   the same in the full 4096-dim layer-26 space (standardized)
  real   argmin d_gold (disc dims)                                           ("more GSM8K-like" only)
  div    argmax d_C (disc dims)                                              (diversity only; representation-space C)
  rand   a random candidate                                                  (control: one draw of k, like B itself)
  lr     argmax log-odds of a gold-vs-B1k logistic regression (disc dims)     (density ratio p_gold/p_synth: where gold is and B is not)
  lrdiv  rank(lr) + rank(d_C)
  knn    argmax [mean dist to the 10 nearest B1k problems - mean dist to the 10 nearest gold problems]  (nonparametric density ratio)
  knndiv rank(knn) + rank(d_C)
d_gold = cosine distance to the nearest gold 1k problem, d_C = to the nearest already chosen problem. Candidates that are
ill-formed or seed copies (mpnet cosine > 0.8 to a seed, the 1k filter's rule) are skipped when an eligible one exists.

  future-dllm python scripts/probes/bestofk.py gen      -> data/synth/probe_methods/bestofk/cands.jsonl
  future-dllm python scripts/probes/bestofk.py embed    -> bestofk/feats.pt (LLaDA features of every candidate)
  embed-venv  python scripts/probes/bestofk.py select   -> data/synth/probe_methods/gsm8k/llada_B2{cov,covF,real,div,rand}.jsonl
  future-dllm python scripts/probes/bestofk.py measure  -> LLaDA-space effective rank / coverage of the selected sets
--mat 1: the same on the M2 canvas (general passage as material in the prompt, candidate 0 = llada_M2; files *_M2, sets llada_M2*).
Solver-filtered rules (need bestofk/solve_{B2,M2}.json from solve_check.py --cands, 10.8): the pool is first cut to candidates the
Llama solver finds well-posed (greedy = majority of 5 samples, not flagged ill-posed; falls back to the eligible pool when none is)
  srand  a random well-posed candidate                 (the filter alone)
  slrdiv lrdiv inside the well-posed pool               (filter + density ratio + repulsion)
then the usual probe reports (dllm_diversity_methods.py report, postfilter_report.py); see scripts/run_bestofk.sh.
"""
from __future__ import annotations

import argparse, json, random, sys, time, types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "data/synth/probe_methods/gsm8k"
BK = ROOT / "data/synth/probe_methods/bestofk"
K_NEW = 4
RULES = ("cov", "covF", "real", "div", "rand", "lr", "lrdiv", "knn", "knndiv", "srand", "slrdiv")
KNN = 10


def paths(args):
    """(set prefix, candidates file, features file, solver labels file) for the B2 or the M2 canvas."""
    pfx = "M2" if args.mat else "B2"
    sfx = "_M2" if args.mat else ""
    return pfx, BK / f"cands{sfx}.jsonl", BK / f"feats{sfx}.pt", BK / f"solve_{pfx}.json"


def read(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def load_module(rel, split_at):
    src = (ROOT / rel).read_text().split(split_at)[0]
    m = types.ModuleType(Path(rel).stem); m.__file__ = str(ROOT / rel)
    exec(compile(src, m.__file__, "exec"), m.__dict__)
    return m


# ----------------------------------------------------------------------------- gen
def cmd_gen(args):
    import torch
    M = load_module("scripts/probes/llada_diversity_methods.py", "\ndef main()")
    rows, convs, clean, seeds = M.prompts(args.n)
    pfx, path, _, _ = paths(args)
    if args.mat:
        convs, _ = M.material_convs(rows, seeds, 0, M.MATERIAL_PLANS[0], 0)
    BK.mkdir(parents=True, exist_ok=True)
    done = {r["cand"] for r in read(path)}
    fh = open(path, "a")
    if 0 not in done:
        for r in read(OUT / f"llada_{pfx}.jsonl")[: args.n]:
            fh.write(json.dumps({**r, "cand": 0, "method": f"llada_{pfx}k"}, ensure_ascii=False) + "\n")
        fh.flush(); done.add(0)
        print(f"[bestofk] candidate 0 = llada_{pfx}", flush=True)
    from llada_chat import LLaDAChat
    llm = LLaDAChat(args.model, batch_size=args.batch_size)
    for k in range(1, K_NEW + 1):
        if k in done:
            continue
        torch.manual_seed(k); torch.cuda.manual_seed_all(k)
        a = argparse.Namespace(name=f"{pfx}k{k}", temp=1.0, b_rho=0.85, c_lam=0.0, batch_size=args.batch_size, bridge=0, edge_rho=0.5,
                               open_tokens=8, release=0.0, mat=args.mat, seed_prompt=0, skel=0, skel_keep=1.0, mplan=0, hard=0, canvas_seed=k)
        outs, src, sec = M.generate(llm, convs, rows, seeds, a)
        for i, (r, o) in enumerate(zip(rows, outs)):
            fh.write(json.dumps({"uid": r["uid"], "seed_ids": r["seed_ids"], "question": M.unecho(clean(o)), "method": f"llada_{pfx}k", "cand": k,
                                 "params": {"temp": 1.0, "b_rho": 0.85, "c_lam": 0.0, "canvas_seed": k, "mat": args.mat}, "source_seed": src[i],
                                 "seconds": round(sec, 2), "generator": "llada"}, ensure_ascii=False) + "\n")
        fh.flush()
        print(f"[bestofk] candidate {k} done: {sec:.1f}s per problem", flush=True)


# ----------------------------------------------------------------------------- embed
def cmd_embed(args):
    import torch
    D = load_module("scripts/probes/domain_dims_score.py", "\nap = argparse.ArgumentParser")
    _, cpath, fpath, _ = paths(args)
    cands = read(cpath)
    md, od, mu, sd, _ = D.select_dims()
    sc = D.Scorer(md, od, mu, sd)
    texts = [c["question"] if c["question"].strip() else "empty" for c in cands]
    Z, FULL, _ = sc.embed(texts, want_tokens=False)
    sets = torch.load(D.OUT / "sets.pt")["sets"]
    torch.save({"uid": [c["uid"] for c in cands], "cand": [c["cand"] for c in cands], "Z": Z, "full": FULL,
                "gold_Z": sets["gold1k"]["Z"], "gold_full": sets["gold1k"]["full"], "test_Z": sets["gsm8k_test"]["Z"], "test_full": sets["gsm8k_test"]["full"],
                "math_dims": md, "other_dims": od}, fpath)
    print(f"[bestofk] embedded {len(cands)} candidates", flush=True)


# ----------------------------------------------------------------------------- select
def cmd_select(args):
    import re, torch
    import numpy as np
    from sentence_transformers import SentenceTransformer
    pfx, cpath, fpath, lpath = paths(args)
    F = torch.load(fpath)
    cands = read(cpath)
    assert [c["uid"] for c in cands] == F["uid"]
    labels = json.load(open(lpath)) if lpath.exists() else None  # solve_check.py --cands: "uid|cand" -> {wellposed, agree, ill, ...}
    lab = lambda i, k: (labels or {}).get(f"{cands[i]['uid']}|{cands[i]['cand']}", {}).get(k)
    wellposed = np.array([bool(lab(i, "wellposed")) for i in range(len(cands))])
    if labels is None:
        print("[bestofk] no solver labels -> s* rules skipped", flush=True)
    PF = load_module("scripts/probes/postfilter_report.py", "\nap = argparse.ArgumentParser")
    seeds = read(ROOT / "data/seeds/gsm8k.jsonl")
    st = SentenceTransformer(str(ROOT / "model/all-mpnet-base-v2"), device="cpu")
    enc = lambda xs: st.encode(xs, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    Es = enc([s["question"] for s in seeds]); Ec = enc([c["question"] for c in cands])
    near_seed = (Ec @ Es.T).max(1)
    eligible = np.array([PF.well_formed(c["question"]) and near_seed[i] <= 0.8 for i, c in enumerate(cands)])

    def standardize(X, ref):
        m, s = ref.float().mean(0), ref.float().std(0).clamp_min(1e-6)
        return torch.nn.functional.normalize((X.float() - m) / s, dim=1)
    spaces = {"disc": (torch.nn.functional.normalize(F["Z"].float(), dim=1), torch.nn.functional.normalize(F["gold_Z"].float(), dim=1)),
              "full": (standardize(F["full"], F["gold_full"]), standardize(F["gold_full"], F["gold_full"]))}
    d_gold = {sp: (1 - (X @ G.T).max(1).values).numpy() for sp, (X, G) in spaces.items()}
    # density-ratio positives (disc dims): gold 1k vs the two B 1k sets (the synthetic distribution to move away from)
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import cross_val_score
    sets = torch.load(ROOT / "data/synth/probe_methods/domain_dims/sets.pt")["sets"]
    synth_Z = torch.cat([sets["B1k"]["Z"], sets["B1k_2nd"]["Z"]]).float()
    Xg, Xs = F["gold_Z"].float().numpy(), synth_Z.numpy()
    Xtr = np.concatenate([Xg, Xs]); ytr = np.concatenate([np.ones(len(Xg)), np.zeros(len(Xs))])
    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=1.0, max_iter=2000)
    cv_auc = float(cross_val_score(clf, scaler.transform(Xtr), ytr, cv=5, scoring="roc_auc").mean())
    clf.fit(scaler.transform(Xtr), ytr)
    lr_score = clf.decision_function(scaler.transform(F["Z"].float().numpy()))
    Xc, G = spaces["disc"]; Sn = torch.nn.functional.normalize(synth_Z, dim=1)
    knn_gold = (1 - (Xc @ G.T)).topk(KNN, dim=1, largest=False).values.mean(1)
    knn_syn = (1 - (Xc @ Sn.T)).topk(KNN, dim=1, largest=False).values.mean(1)
    knn_score = (knn_syn - knn_gold).numpy()
    sp_lr = float(np.corrcoef(lr_score, -d_gold["disc"])[0, 1]); sp_knn = float(np.corrcoef(knn_score, -d_gold["disc"])[0, 1])
    print(f"[bestofk] gold-vs-B1k logreg 5-fold AUC {cv_auc:.3f}; corr(lr, -d_gold) {sp_lr:.2f}; corr(knn, -d_gold) {sp_knn:.2f}; corr(lr, knn) {np.corrcoef(lr_score, knn_score)[0,1]:.2f}", flush=True)
    by_uid = {}
    for i, c in enumerate(cands):
        by_uid.setdefault(c["uid"], []).append(i)
    uids = [u for u in dict.fromkeys(c["uid"] for c in cands)]
    rng = random.Random(0)
    summary = {}
    for rule in RULES:
        if rule.startswith("s") and labels is None:
            continue
        sp = "full" if rule == "covF" else "disc"
        X = spaces[sp][0]
        chosen_idx, chosen_rows = [], []
        for u in uids:
            idx = by_uid[u]
            pool = [i for i in idx if eligible[i]] or idx
            if rule.startswith("s"):
                pool = [i for i in pool if wellposed[i]] or pool
            if rule in ("rand", "srand"):
                pick = rng.choice(pool)
            else:
                dg = np.array([d_gold[sp][i] for i in pool])
                if chosen_idx:
                    C = X[chosen_idx]
                    dc = np.array([(1 - (X[i] @ C.T).max()).item() for i in pool])
                else:
                    dc = np.zeros(len(pool))
                r_real = (-dg).argsort().argsort()  # rank: 0 = farthest from gold ... high = closest
                r_div = dc.argsort().argsort()      # high = farthest from the chosen set
                r_lr = lr_score[pool].argsort().argsort(); r_knn = knn_score[pool].argsort().argsort()  # high = gold-dense, B-sparse
                score = {"cov": r_real + r_div, "covF": r_real + r_div, "real": r_real.astype(float), "div": r_div.astype(float),
                         "lr": r_lr.astype(float), "lrdiv": r_lr + r_div, "knn": r_knn.astype(float), "knndiv": r_knn + r_div,
                         "slrdiv": r_lr + r_div}[rule]
                pick = pool[int(np.argmax(score + 1e-6 * np.random.RandomState(len(chosen_idx)).rand(len(pool))))]
            chosen_idx.append(pick)
            c = dict(cands[pick]); c["method"] = f"llada_{pfx}{rule}"; c["rule"] = rule
            chosen_rows.append(c)
        with open(OUT / f"llada_{pfx}{rule}.jsonl", "w") as fh:
            for c in chosen_rows:
                fh.write(json.dumps(c, ensure_ascii=False) + "\n")
        cand_hist = {k: sum(c["cand"] == k for c in chosen_rows) for k in range(K_NEW + 1)}
        summary[rule] = {"cand_hist": cand_hist, "mean_d_gold_disc": float(np.mean([d_gold["disc"][i] for i in chosen_idx])),
                         "mean_d_gold_full": float(np.mean([d_gold["full"][i] for i in chosen_idx])),
                         "eligible_share": float(np.mean([eligible[i] for i in chosen_idx])),
                         "mean_lr": float(np.mean(lr_score[chosen_idx])), "mean_knn": float(np.mean(knn_score[chosen_idx]))}
        if labels is not None:
            summary[rule]["solver"] = {k: float(np.mean([bool(lab(i, k)) for i in chosen_idx])) for k in ("wellposed", "agree", "ill")}
        print(f"[bestofk] {rule:6s} chosen cand hist {cand_hist}  mean d_gold disc {summary[rule]['mean_d_gold_disc']:.4f}  lr {summary[rule]['mean_lr']:+.2f}  knn {summary[rule]['mean_knn']:+.4f}  eligible {summary[rule]['eligible_share']:.2f}  solver {summary[rule].get('solver')}", flush=True)
    summary["candidates"] = {"n": len(cands), "eligible_share": float(eligible.mean()), "seed_copy_share": float((near_seed > 0.8).mean()),
                             "well_formed_share": float(np.mean([PF.well_formed(c["question"]) for c in cands])),
                             "gold_vs_B1k_logreg_cv_auc": cv_auc, "corr_lr_negdgold": sp_lr, "corr_knn_negdgold": sp_knn,
                             "mean_lr_all": float(lr_score.mean()), "mean_knn_all": float(knn_score.mean()),
                             "per_uid_eligible": {str(k): sum(1 for u in uids if sum(eligible[i] for i in by_uid[u]) == k) for k in range(K_NEW + 2)}}
    if labels is not None:
        summary["candidates"]["solver_all"] = {k: float(np.mean([bool(lab(i, k)) for i in range(len(cands))])) for k in ("wellposed", "agree", "ill")}
        summary["candidates"]["solver_cand0"] = {k: float(np.mean([bool(lab(i, k)) for i in range(len(cands)) if cands[i]["cand"] == 0])) for k in ("wellposed", "agree", "ill")}
        summary["candidates"]["per_uid_wellposed_eligible"] = {str(k): sum(1 for u in uids if sum(eligible[i] and wellposed[i] for i in by_uid[u]) == k) for k in range(K_NEW + 2)}
    json.dump(summary, open(BK / f"select_summary{'_M2' if args.mat else ''}.json", "w"), indent=1)
    print(json.dumps(summary["candidates"]), flush=True)


# ----------------------------------------------------------------------------- measure (LLaDA space)
def cmd_measure(args):
    import torch
    D = load_module("scripts/probes/domain_dims_score.py", "\nap = argparse.ArgumentParser")
    pfx, cpath, fpath, _ = paths(args)
    F = torch.load(fpath)
    cands = read(cpath)
    key = {(c["uid"], c["cand"]): i for i, c in enumerate(cands)}
    sets = torch.load(D.OUT / "sets.pt")["sets"]
    L = ["| set | n | disc: eff. rank | disc: mean pairwise dist | full: eff. rank | d(test -> set) disc | d(test -> set) full |", "|---|---|---|---|---|---|---|"]
    def row(name, Z, FULL):
        d1, e1 = D.diversity(Z, n=len(Z), reps=1); d2, e2 = D.diversity(FULL, n=len(FULL), reps=1)
        return f"| {name} | {len(Z)} | {e1:.1f} | {d1:.3f} | {e2:.1f} | {D.coverage(F['test_Z'], Z):.4f} | {D.coverage(F['test_full'], FULL):.4f} |"
    for rule in ("", *RULES):
        rows = read(OUT / f"llada_{pfx}{rule}.jsonl")[:128]
        if not rows:
            continue
        idx = [key[(r["uid"], r.get("cand", 0))] for r in rows]
        L.append(row(f"llada_{pfx}{rule}", F["Z"][idx], F["full"][idx]))
    g = torch.randperm(1000, generator=torch.Generator().manual_seed(0))[:128]
    L.append(row("gold1k (128 sample)", sets["gold1k"]["Z"][g], sets["gold1k"]["full"][g]))
    L.append(row("gsm8k_test (128 sample)", sets["gsm8k_test"]["Z"][g], sets["gsm8k_test"]["full"][g]))
    (BK / f"measure{'_M2' if args.mat else ''}.md").write_text("\n".join(L))
    print("\n".join(L))


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("cmd", choices=["gen", "embed", "select", "measure"])
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--batch-size", type=int, default=16)
ap.add_argument("--model", default=str(ROOT / "model/LLaDA-8B-Instruct"))
ap.add_argument("--mat", type=int, default=0, help="1: M2 canvas (general passage as material), files *_M2, sets llada_M2*")
args = ap.parse_args()
{"gen": cmd_gen, "embed": cmd_embed, "select": cmd_select, "measure": cmd_measure}[args.cmd](args)
