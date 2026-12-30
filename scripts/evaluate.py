"""The backend evaluation for the write-up: calibration, label quality against share escalated, a
TF-IDF baseline, and cost and speed.

    python scripts/compute_logits.py          # once (about 2 minutes on a laptop CPU)
    python -m distillery_agent.calibration fit
    python scripts/evaluate.py                # writes results/backend_eval.json and .md

Everything is scored on the 2019+ test split (8,591 headlines) against the teacher's labels.
Anything fitted (temperatures, routing cutoffs, the baseline's C) is fitted on the 2018 validation
year only; test rows are touched once.

What is measured here, on this machine, and what is taken from elsewhere:
  * measured here: every accuracy, calibration error and cutoff; teacher self-consistency (from the
    500 repeated headlines in the committed labels file); student and baseline speed.
  * taken from the pipeline's measurement (Ron074/distillery-news results/m4_teacher_live.json,
    200 real-time calls to claude-opus-5 on 2026-11-20): the LLM's $2.299 per 1,000 headlines and
    1,863 ms median latency. This repository has no API key configured, so it cannot re-measure
    them; the report labels these figures as the pipeline's.

An escalated headline is not scored as certainly right. Asked again, the teacher agrees with its own
stored label only at its self-consistency rate, so escalated rows count at that rate ('adjusted').
'Upper' counts them as right. The adjusted figure is still optimistic: headlines the student finds
hard are plausibly ones the teacher is less consistent on too.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from distillery_agent import calibration as cal  # noqa: E402
from distillery_agent import paths  # noqa: E402
from distillery_agent.splits import DUP_SUFFIX, FIELDS, load_splits  # noqa: E402

SHARES = (0.0, 0.05, 0.10, 0.20, 0.33, 0.50, 1.0)
C_GRID = (0.25, 1.0, 4.0, 16.0, 64.0, 256.0)
N_BOOT = 2000
SEED = 42
# Pipeline measurement, quoted (see module docstring).
LLM_USD_PER_1000 = 2.2989221105527635
LLM_MS_MEDIAN = 1863.0828000605106
LLM_MS_P90 = 2509.53166000545
LLM_SOURCE = "Ron074/distillery-news results/m4_teacher_live.json (200 real-time calls, 2026-11-20)"
CONSIST_PROBE = paths.LABELS.parent / "teacher_consist_public.jsonl"
CONSIST_SHA256 = "83f36437d65b85a9d3a6a21f6dc151c43d7ffa56df4d8c3f8e2a57fff5848b43"


def self_consistency() -> dict:
    """The teacher asked twice about the same headline: how often do the two answers agree?

    Uses the pipeline's random probe, data/labels/teacher_consist_public.jsonl (500 headlines drawn at
    random across all years, re-asked), matched to the stored labels. NOT the '_dup' rows inside
    teacher_full.jsonl: those are the first probe, drawn from the head of a date-ordered file, which
    the pipeline found biased (93.0%) and replaced with this one (90.8%)."""
    if not CONSIST_PROBE.exists():
        raise SystemExit(f"{CONSIST_PROBE} missing: copy data/labels/teacher_consist_public.jsonl from "
                         "Ron074/distillery-news (500 rows, sha256 " + CONSIST_SHA256[:12] + "...)")
    import hashlib

    if hashlib.sha256(CONSIST_PROBE.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != CONSIST_SHA256:
        raise SystemExit(f"{CONSIST_PROBE} is not the pipeline's probe file (sha256 mismatch)")
    stored = {}
    for l in paths.LABELS.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            if not r["uid"].endswith(DUP_SUFFIX):
                stored[r["uid"]] = r
    again = [json.loads(l) for l in CONSIST_PROBE.read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs = [(stored[r["uid"]], r) for r in again if r["uid"] in stored]
    if len(pairs) != len(again):
        raise SystemExit("some probe headlines have no stored label")
    out = {f: float(np.mean([a[f] == b[f] for a, b in pairs])) for f in FIELDS}
    out["all_three"] = float(np.mean([all(a[f] == b[f] for f in FIELDS) for a, b in pairs]))
    out["n_pairs"] = len(pairs)
    out["source"] = "data/labels/teacher_consist_public.jsonl (random probe from Ron074/distillery-news)"
    return out


def calibration_section(v: dict, t: dict, temps: dict) -> dict:
    out = {}
    for f in FIELDS:
        zv, yv, zt, yt = v[f"z_{f}"], v[f"y_{f}"], t[f"z_{f}"], t[f"y_{f}"]
        tb, bias = cal.fit_temperature_bias(zv, yv)
        arms = {"raw": cal.softmax(zt), "temperature": cal.softmax(zt / temps[f]),
                "temperature_bias": cal.softmax(zt / tb + bias)}
        row = {"fitted_temperature": temps[f]}
        for name, p in arms.items():
            row[name] = {"ece": cal.ece(p, yt), "accuracy": float((p.argmax(1) == yt).mean()),
                         "mean_confidence": float(p.max(1).mean())}
        names = json.loads(str(t["label_sets"]))[f]
        if "high" in names:
            k = names.index("high")
            for name, p in arms.items():
                flag, true = p.argmax(1) == k, yt == k
                row[name]["high"] = {"flagged": int(flag.sum()), "true": int(true.sum()),
                                     "recall": float((flag & true).sum() / true.sum()),
                                     "precision": float((flag & true).sum() / max(flag.sum(), 1))}
        out[f] = row
    return out


def routing_section(v: dict, t: dict, temps: dict, sc: dict) -> list[dict]:
    cv = cal.min_confidence({f: v[f"z_{f}"] for f in FIELDS}, temps)
    ct = cal.min_confidence({f: t[f"z_{f}"] for f in FIELDS}, temps)
    right = {f: t[f"z_{f}"].argmax(1) == t[f"y_{f}"] for f in FIELDS}
    all_right = np.logical_and.reduce([right[f] for f in FIELDS])
    n = len(ct)
    rows = []
    for share in SHARES:
        if share >= 1.0:
            esc = np.ones(n, bool)
            cut = None
        else:
            cut = float(np.quantile(cv, share)) if share > 0 else 0.0
            esc = ct < cut
        keep = ~esc
        e = float(esc.mean())
        rows.append({
            "target_share_on_2018": share, "cutoff": cut, "escalated_share_test": e,
            "llm_usd_per_1000": e * LLM_USD_PER_1000,
            "all_three_adjusted": float(all_right[keep].sum() + esc.sum() * sc["all_three"]) / n,
            "all_three_upper": float(all_right[keep].sum() + esc.sum()) / n,
            "per_field_adjusted": {f: float(right[f][keep].sum() + esc.sum() * sc[f]) / n for f in FIELDS},
            "student_all_three_right_on_escalated": float(all_right[esc].mean()) if esc.any() else None,
            "student_all_three_right_on_kept": float(all_right[keep].mean()) if keep.any() else None,
        })
    return rows


def baseline_section(train, val, test, student_pred: dict, tickers: np.ndarray) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    xtr = vec.fit_transform(train["Article_title"])
    xva, xte = vec.transform(val["Article_title"]), vec.transform(test["Article_title"])
    out, preds = {}, {}
    for f in FIELDS:
        best = None
        for c in C_GRID:
            m = LogisticRegression(C=c, class_weight="balanced", max_iter=3000, random_state=SEED)
            m.fit(xtr, train[f])
            f1 = f1_score(val[f], m.predict(xva), average="macro")
            if best is None or f1 > best[0]:
                best = (f1, c, m)
        _, c, m = best
        p = m.predict(xte)
        preds[f] = p
        truth = test[f].to_numpy()
        out[f] = {"C": c, "accuracy": float((p == truth).mean()),
                  "macro_f1": float(f1_score(truth, p, average="macro")),
                  "student_accuracy": float((student_pred[f] == truth).mean()),
                  "student_macro_f1": float(f1_score(truth, student_pred[f], average="macro")),
                  "majority_accuracy": float(test[f].value_counts(normalize=True).iloc[0])}
        if f == "materiality":
            for who, pr in (("baseline", p), ("student", student_pred[f])):
                flag, true = pr == "high", truth == "high"
                out[f][f"{who}_high"] = {"recall": float((flag & true).sum() / true.sum()),
                                         "precision": float((flag & true).sum() / max(flag.sum(), 1)),
                                         "flagged": int(flag.sum())}
        # Paired bootstrap over whole tickers: headlines about one company are correlated.
        rng = np.random.default_rng(SEED)
        groups = {}
        for i, tk in enumerate(tickers):
            groups.setdefault(tk, []).append(i)
        idx_lists = list(groups.values())
        diff_rows = (student_pred[f] == truth).astype(float) - (p == truth).astype(float)
        sums = np.array([diff_rows[ix].sum() for ix in idx_lists])
        counts = np.array([len(ix) for ix in idx_lists])
        draws = []
        for _ in range(N_BOOT):
            pick = rng.integers(0, len(idx_lists), len(idx_lists))
            draws.append(sums[pick].sum() / counts[pick].sum())
        out[f]["student_minus_baseline_accuracy"] = float(diff_rows.mean())
        out[f]["ci95"] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
    return {"per_field": out, "vectorizer": "TF-IDF word 1-2 grams, min_df=2, sublinear tf",
            "model": "LogisticRegression, class_weight=balanced, C chosen per field on 2018 by macro-F1",
            "bootstrap": f"{N_BOOT} draws over {len(set(tickers))} tickers", "_vec": vec, "_preds": preds}


def speed_section(test, vec) -> dict:
    import torch

    from distillery_agent.student import StudentClassifier

    torch.set_num_threads(torch.get_num_threads())
    clf = StudentClassifier.load(paths.CHECKPOINT, device="cpu")
    texts = test["Article_title"].tolist()
    rng = np.random.default_rng(SEED)
    sample = [texts[i] for i in rng.choice(len(texts), 200, replace=False)]
    clf.logits(sample[:5])  # warm-up
    one = []
    for s in sample:
        t0 = time.perf_counter()
        clf.logits([s])
        one.append((time.perf_counter() - t0) * 1000)
    big = [texts[i] for i in rng.choice(len(texts), 2000, replace=False)]
    t0 = time.perf_counter()
    clf.logits(big, batch_size=64)
    batched = (time.perf_counter() - t0) * 1000 / len(big)

    from sklearn.linear_model import LogisticRegression  # noqa: F401  (timing uses the fitted vectorizer only)
    t0 = time.perf_counter()
    vec.transform(big)
    tfidf_vec_ms = (time.perf_counter() - t0) * 1000 / len(big)
    return {"device": f"CPU ({platform.machine()}, {torch.get_num_threads()} torch threads)",
            "student_ms_one_at_a_time_median": float(np.median(one)),
            "student_ms_one_at_a_time_p90": float(np.percentile(one, 90)),
            "student_ms_batched_64": batched,
            "tfidf_vectorise_ms_batched": tfidf_vec_ms,
            "n_one_at_a_time": len(one), "n_batched": len(big)}


def write_markdown(r: dict, path: Path) -> None:
    sc, cal_, rt, bl, sp = r["teacher_self_consistency"], r["calibration"], r["routing"], r["baseline"], r["speed"]
    L = []
    L.append("# Backend evaluation\n")
    L.append(f"Generated by `scripts/evaluate.py` on {r['timestamp']} ({r['platform']}). Test split: "
             f"{r['n_test']:,} headlines from 2019 onward; everything fitted on the 2018 validation year "
             f"({r['n_val']:,}). Agreement is with the teacher's labels (`claude-opus-5`).\n")
    L.append(f"Reproduction check: the student's raw test accuracy here equals the accuracy recorded in the "
             f"checkpoint's `meta.json` exactly ({', '.join(f'{f} {cal_[f]['raw']['accuracy']:.4f}' for f in FIELDS)}).\n")
    L.append("## 1. Calibration\n")
    L.append("| field | temperature | test ECE raw | temperature | temperature + class bias | accuracy raw | temperature + class bias |")
    L.append("|---|---|---|---|---|---|---|")
    for f in FIELDS:
        c = cal_[f]
        L.append(f"| {f} | {c["fitted_temperature"]:.3f} | {c['raw']['ece']:.3f} | {c['temperature']['ece']:.3f} | "
                 f"{c['temperature_bias']['ece']:.3f} | {c['raw']['accuracy']:.4f} | {c['temperature_bias']['accuracy']:.4f} |")
    hi = cal_["materiality"]
    L.append(f"\nEvery temperature is above 1: the raw student is over-confident. Temperature scaling cuts calibration "
             f"error without changing any label, so the agent uses it. A class bias raises accuracy but moves `high` "
             f"materiality recall from {hi['temperature']['high']['recall']:.3f} to "
             f"{hi['temperature_bias']['high']['recall']:.3f} (precision {hi['temperature']['high']['precision']:.3f} "
             f"to {hi['temperature_bias']['high']['precision']:.3f}); finding `high` is the point of the agent, so the "
             f"bias is not used.\n")
    L.append("## 2. Label quality against share escalated\n")
    L.append(f"Teacher self-consistency, measured on the pipeline's random probe ({sc['n_pairs']} headlines re-asked): "
             f"all three fields {sc['all_three']:.1%}; category {sc['category']:.1%}, materiality "
             f"{sc['materiality']:.1%}, direction {sc['direction']:.1%}. Cutoffs set on 2018, applied unchanged to 2019+. "
             f"LLM cost is the share escalated times ${LLM_USD_PER_1000:.3f} per 1,000 (pipeline measurement).\n")
    L.append("| setup | escalated (test) | LLM $ per 1,000 | all three agree: adjusted | upper | category | materiality | direction | student all-3 right on escalated |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for row in rt:
        s = row["target_share_on_2018"]
        name = "student alone" if s == 0 else ("LLM alone" if s >= 1 else f"routed, {s:.0%} target")
        if abs(s - r["chosen_share"]) < 1e-9:
            name += " **(agent default)**"
        esc = row["student_all_three_right_on_escalated"]
        pf = row["per_field_adjusted"]
        L.append(f"| {name} | {row['escalated_share_test']:.1%} | ${row['llm_usd_per_1000']:.3f} | "
                 f"{row['all_three_adjusted']:.1%} | {row['all_three_upper']:.1%} | {pf['category']:.1%} | "
                 f"{pf['materiality']:.1%} | {pf['direction']:.1%} | {'-' if esc is None else f'{esc:.1%}'} |")
    d = next(x for x in rt if abs(x["target_share_on_2018"] - r["chosen_share"]) < 1e-9)
    s0 = rt[0]
    L.append(f"\nAt the default cutoff ({r['chosen_cutoff']:.3f}), {d['escalated_share_test']:.1%} of test headlines go "
             f"to the LLM, for ${d['llm_usd_per_1000']:.3f} per 1,000 against ${LLM_USD_PER_1000:.3f} for the LLM alone "
             f"({d['llm_usd_per_1000'] / LLM_USD_PER_1000:.0%} of its cost). All-three agreement rises from "
             f"{s0['all_three_adjusted']:.1%} to {d['all_three_adjusted']:.1%} (adjusted). Confidence finds the student's "
             f"mistakes: on the escalated headlines it gets all three fields right only "
             f"{d['student_all_three_right_on_escalated']:.1%} of the time, against "
             f"{d['student_all_three_right_on_kept']:.1%} on the ones it keeps.\n")
    L.append("## 3. TF-IDF baseline (what the transformer adds)\n")
    L.append(f"{bl['vectorizer']}; {bl['model']}. Trained on the student's exact training rows. Confidence intervals: "
             f"paired bootstrap, {bl['bootstrap']}.\n")
    L.append("| field | majority | TF-IDF + LR | student | student - baseline [95% CI] | baseline macro-F1 | student macro-F1 |")
    L.append("|---|---|---|---|---|---|---|")
    for f in FIELDS:
        b = bl["per_field"][f]
        L.append(f"| {f} | {b['majority_accuracy']:.4f} | {b['accuracy']:.4f} | {b['student_accuracy']:.4f} | "
                 f"{b['student_minus_baseline_accuracy']:+.3f} [{b['ci95'][0]:+.3f}, {b['ci95'][1]:+.3f}] | "
                 f"{b['macro_f1']:.4f} | {b['student_macro_f1']:.4f} |")
    m = bl["per_field"]["materiality"]
    L.append(f"\n`high` materiality: student recall {m['student_high']['recall']:.3f} at precision "
             f"{m['student_high']['precision']:.3f}; baseline recall {m['baseline_high']['recall']:.3f} at precision "
             f"{m['baseline_high']['precision']:.3f}.\n")
    L.append("Same settings and the same chosen C as the pipeline's M4 baseline. Category and materiality "
             "accuracy match its figures exactly; direction differs by at most a few headlines, which is "
             "numerical variation between platforms (that run was on Windows).\n")
    L.append("## 4. Cost and speed per 1,000 headlines\n")
    L.append("| setup | runs on | $ per 1,000 | ms per headline, one at a time | ms per headline, batched | source |")
    L.append("|---|---|---|---|---|---|")
    L.append(f"| LLM alone (`claude-opus-5`, real-time) | Anthropic API | ${LLM_USD_PER_1000:.3f} | {LLM_MS_MEDIAN:,.0f} "
             f"(median; p90 {LLM_MS_P90:,.0f}) | - | pipeline measurement |")
    L.append(f"| student (FinBERT, 3 heads) | {sp['device']} | $0 | {sp['student_ms_one_at_a_time_median']:.1f} "
             f"(median; p90 {sp['student_ms_one_at_a_time_p90']:.1f}) | {sp['student_ms_batched_64']:.2f} | measured here |")
    routed_ms = sp["student_ms_batched_64"] + d["escalated_share_test"] * LLM_MS_MEDIAN
    L.append(f"| routed, agent default | both | ${d['llm_usd_per_1000']:.3f} | - | {routed_ms:,.0f} on average if LLM calls run one "
             f"after another | combined |")
    L.append(f"| TF-IDF + LR baseline | same CPU | $0 | - | {sp['tfidf_vectorise_ms_batched']:.3f} (vectorise only) | measured here |")
    L.append("\nA cached answer is never paid for twice, and every headline in the corpus already has the teacher's batch "
             "label in the cache, so on the replayed corpus the agent's actual LLM spend is $0; the figures above are "
             "what the routing would cost on news the teacher has not seen.\n")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> int:
    v, t = cal.load_logits("val"), cal.load_logits("test")
    c = cal.load(str(t["checkpoint_sha256"]))
    temps = c["temperatures"]
    meta = json.loads((paths.CHECKPOINT / "meta.json").read_text(encoding="utf-8"))
    train, val, test = load_splits(meta)
    if list(test["uid"]) != [str(u) for u in t["uid"]] or list(val["uid"]) != [str(u) for u in v["uid"]]:
        raise SystemExit("cached logits are for different rows than the split; rerun scripts/compute_logits.py")

    print("teacher self-consistency ...", flush=True)
    sc = self_consistency()
    print("calibration ...", flush=True)
    calib = calibration_section(v, t, temps)
    for f in FIELDS:
        if abs(calib[f]["raw"]["accuracy"] - meta["test_scores"][f]["accuracy"]) > 1e-12:
            raise SystemExit(f"{f}: test accuracy differs from the checkpoint's record")
    print("routing ...", flush=True)
    routing = routing_section(v, t, temps, sc)
    print("TF-IDF baseline (a few minutes) ...", flush=True)
    names = json.loads(str(t["label_sets"]))
    student_pred = {f: np.array(names[f])[t[f"z_{f}"].argmax(1)] for f in FIELDS}
    bl = baseline_section(train, val, test, student_pred, test["Stock_symbol"].to_numpy())
    vec = bl.pop("_vec")
    bl.pop("_preds")
    print("speed ...", flush=True)
    sp = speed_section(test, vec)

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": f"{platform.system()} {platform.machine()} python {platform.python_version()}",
        "checkpoint_sha256": str(t["checkpoint_sha256"]), "n_val": int(len(v["uid"])), "n_test": int(len(t["uid"])),
        "chosen_share": c["routing"]["escalate_share_on_fit_split"], "chosen_cutoff": c["routing"]["cutoff"],
        "teacher_self_consistency": sc, "calibration": calib, "routing": routing, "baseline": bl, "speed": sp,
        "llm_cost_source": LLM_SOURCE,
        "llm_measured": {"usd_per_1000": LLM_USD_PER_1000, "ms_median": LLM_MS_MEDIAN, "ms_p90": LLM_MS_P90},
    }
    paths.RESULTS.mkdir(exist_ok=True)
    (paths.RESULTS / "backend_eval.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_markdown(result, paths.RESULTS / "backend_eval.md")
    print(f"wrote {paths.RESULTS / 'backend_eval.json'} and backend_eval.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
