"""Ablation study for the PersonaMem v1 evaluation.

Runs the SAME random sample of questions through three configurations and
reports how much accuracy each architectural component contributes:

  * full           — gatekeeper ON,  supersession ON   (the system as built)
  * no_gatekeeper  — gatekeeper OFF (admit every extracted atom)
  * no_supersession— supersession OFF (contradictory traits are allowed to coexist)

Forgetting is deliberately NOT ablated here. The decay sweep is a longitudinal
mechanism that is never triggered during the single-pass ingest-then-query
protocol of a benchmark question, so toggling it cannot change benchmark
accuracy. Its contribution is isolated separately in the forgetting-law
verification (§4.6, Forgetting Efficacy = 1.0). Reporting a third ablation row
that is a guaranteed no-op would be misleading, so it is excluded by design.

Each configuration runs in its own fresh, isolated store so the runs cannot
contaminate one another, and every configuration sees the identical question
sample (fixed seed). Paired bootstrap confidence intervals on the accuracy drop
are reported via evaluation.significance.

Usage:
    python -m evaluation.ablation --n 50 --output results/ablation.json

Cost note: this runs the full ingestion pipeline three times, so wall-clock is
roughly 3x a single PersonaMem run. Start with a small --n to smoke-test.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import pandas as pd

# Reuse the dataset helpers and paths from the main runner (importing it sets
# its own temp dirs, which we override per-configuration below).
from evaluation import personamem_eval as pm
from evaluation.significance import bootstrap_paired_diff

# (label, env flags applied for this configuration)
CONFIGS = [
    ("full",            {"ABLATE_GATEKEEPER": "0", "ABLATE_SUPERSESSION": "0"}),
    ("no_gatekeeper",   {"ABLATE_GATEKEEPER": "1", "ABLATE_SUPERSESSION": "0"}),
    ("no_supersession", {"ABLATE_GATEKEEPER": "0", "ABLATE_SUPERSESSION": "1"}),
]


def _sample(n: int) -> pd.DataFrame:
    df = pd.read_csv(pm.QUESTIONS_CSV)
    sampled = df.sample(n=min(n, len(df)), random_state=42).reset_index(drop=True)
    return sampled


def _run_config(label: str, flags: dict[str, str],
                sampled: pd.DataFrame, ctx_by_hash: dict) -> dict:
    # Fresh, isolated store for THIS configuration.
    os.environ["SQLITE_PATH"] = tempfile.mktemp(suffix=".db", prefix=f"abl_{label}_")
    os.environ["CHROMA_PERSIST_DIR"] = tempfile.mkdtemp(prefix=f"abl_{label}_chroma_")
    for k, v in flags.items():
        os.environ[k] = v

    # Rebuild settings + agent so the new flags and store paths take effect.
    from backend.config import get_settings
    get_settings.cache_clear()
    from backend.core.agent import Agent
    agent = Agent()

    print(f"\n{'=' * 70}\nCONFIG: {label}   flags={flags}\n{'=' * 70}")

    marks: list[bool] = []
    per_type: dict[str, list[bool]] = {}
    results = []
    t_start = time.time()

    for i, row in sampled.iterrows():
        ctx_msgs = pm._ctx_for_question(row, ctx_by_hash)
        if ctx_msgs is None:
            continue
        end = int(row["end_index_in_shared_context"])
        ctx_msgs = ctx_msgs[:end]
        user_turns = [m["content"] for m in ctx_msgs
                      if isinstance(m, dict) and m.get("role") == "user"]
        uid = f"abl_{label}_{row['persona_id']}_{row['question_id'][:8]}"
        for utext in user_turns:
            try:
                agent.chat(uid, utext, generate_reply=False)
            except Exception:
                continue
        mcq = pm._format_mcq(row["user_question_or_message"], row["all_options"])
        try:
            reply = agent.chat(uid, mcq, generate_reply=True).reply
        except Exception:
            continue
        picked = pm._parse_letter(reply)
        gold = str(row["correct_answer"]).strip().lower()
        ok = picked == gold
        marks.append(ok)
        per_type.setdefault(row["question_type"], []).append(ok)
        results.append({"question_id": row["question_id"],
                        "question_type": row["question_type"],
                        "picked": picked, "gold": gold, "correct": ok})
        print(f"  [{i+1}/{len(sampled)}] {'OK' if ok else 'XX'} "
              f"{row['question_type']}")

    acc = sum(marks) / len(marks) if marks else 0.0
    print(f"\n  {label}: {sum(marks)}/{len(marks)} = {acc:.1%}  "
          f"({(time.time()-t_start)/60:.1f} min)")
    return {"label": label, "accuracy": acc, "n": len(marks),
            "marks": marks, "per_type": per_type, "results": results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--output", type=str, default="results/ablation.json")
    args = ap.parse_args()

    if not pm.QUESTIONS_CSV.exists() or not pm.CONTEXTS_JSONL.exists():
        raise SystemExit("dataset missing — run: python data/download_personamem.py")

    sampled = _sample(args.n)
    ctx_by_hash = pm._build_context_index()
    print(f"ablation over {len(sampled)} questions x {len(CONFIGS)} configs")

    runs = {cfg: _run_config(cfg, flags, sampled, ctx_by_hash)
            for cfg, flags in CONFIGS}

    # Align each ablation to the full run question-by-question for paired stats.
    full = runs["full"]
    full_by_q = {r["question_id"]: r["correct"] for r in full["results"]}
    print(f"\n{'=' * 70}\nABLATION SUMMARY (paired vs full system)\n{'=' * 70}")
    print(f"  {'config':<18}{'accuracy':>10}{'Δ vs full':>12}{'95% CI':>22}{'p':>10}")
    summary = []
    for cfg in ["full", "no_gatekeeper", "no_supersession"]:
        r = runs[cfg]
        if cfg == "full":
            print(f"  {cfg:<18}{r['accuracy']:>9.1%}{'—':>12}{'—':>22}{'—':>10}")
            summary.append({"config": cfg, "accuracy": r["accuracy"], "n": r["n"]})
            continue
        # paired arrays over the questions both runs answered
        common = [q for q in full_by_q if q in {x["question_id"] for x in r["results"]}]
        r_by_q = {x["question_id"]: x["correct"] for x in r["results"]}
        a = [full_by_q[q] for q in common]
        b = [r_by_q[q] for q in common]
        d = bootstrap_paired_diff(a, b)
        print(f"  {cfg:<18}{r['accuracy']:>9.1%}{d['diff']:>+12.1%}"
              f"   [{d['ci'][0]:+.2f},{d['ci'][1]:+.2f}]{d['p_value']:>10.4f}")
        summary.append({"config": cfg, "accuracy": r["accuracy"], "n": r["n"],
                        "drop_vs_full": d["diff"], "ci": d["ci"],
                        "p_value": d["p_value"]})

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "runs": runs}, f, indent=2)
    print(f"\n  wrote {args.output}")


if __name__ == "__main__":
    main()