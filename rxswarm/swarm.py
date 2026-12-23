"""Swarm learning simulation: pharmacies train one model by swapping weights, never records.

Task: which label section does a sentence come from (interaction, contraindication, dosing...)?
The FDA's own section headings are the ground truth, so no labels are invented.
All peers run in one process. This shows the learning protocol; it is not a secure network.
"""
import hashlib
import json
import re
import zlib

import numpy as np

from . import labels

SECTIONS = ["contraindications", "drug_interactions", "adverse_reactions", "dosage_and_administration",
            "indications_and_usage", "pregnancy"]
DIM = 4096
SITES = {  # each simulated pharmacy sees only its own specialty's drugs
    "cardiology": "warfarin apixaban clopidogrel lisinopril losartan spironolactone furosemide amlodipine diltiazem "
                  "metoprolol carvedilol digoxin amiodarone simvastatin atorvastatin",
    "psychiatry_neurology": "sertraline fluoxetine venlafaxine alprazolam lithium carbamazepine phenytoin topiramate valproate sumatriptan",
    "infection": "clarithromycin ciprofloxacin doxycycline metronidazole fluconazole rifampin linezolid amoxicillin",
    "community": "ibuprofen meloxicam metformin glipizide pioglitazone levothyroxine prednisone allopurinol omeprazole montelukast tramadol",
}
TEST = ("rivaroxaban enalapril valsartan propranolol verapamil rosuvastatin citalopram lamotrigine zolpidem "
        "levofloxacin azithromycin ketoconazole naproxen celecoxib sitagliptin empagliflozin famotidine colchicine").split()


def clean(sentence):
    """Remove section numbers and capitalised headings, which would give the answer away."""
    s = re.sub(r"\b\d+(?:\.\d+)+\b|^\s*\d+\s+|\(\s*[\d., ]+\s*\)|\[\s*see[^\]]*\]", " ", sentence, flags=re.I)
    return " ".join(re.sub(r"\b[A-Z]{4,}(?:\s+(?:AND|OF|IN|&|[A-Z]{4,}))*\b", " ", s).lower().split())


def features(text):
    x = np.zeros(DIM)
    words = re.findall(r"[a-z]+", text)
    for gram in words + [f"{a} {b}" for a, b in zip(words, words[1:])]:
        x[zlib.crc32(gram.encode()) % DIM] += 1
    return x / (np.linalg.norm(x) or 1)


def dataset(drugs, exclude=frozenset()):
    texts, y = [], []
    for d in drugs:
        for i, section in enumerate(SECTIONS):
            for s in labels.sentences(d, section):
                t = clean(s)
                if len(t.split()) >= 6 and t not in exclude:
                    texts.append(t)
                    y.append(i)
    return texts, np.array([features(t) for t in texts]), np.array(y)


def train(w, x, y, epochs=2, lr=2.0, batch=64, seed=0):
    rng, w = np.random.default_rng(seed), w.copy()
    for _ in range(epochs):
        for idx in np.array_split(rng.permutation(len(y)), max(1, len(y) // batch)):
            z = x[idx] @ w
            p = np.exp(z - z.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            p[np.arange(len(idx)), y[idx]] -= 1
            w -= lr * (x[idx].T @ p / len(idx) + 1e-5 * w)
    return w


def macro_f1(w, x, y):
    pred, scores = (x @ w).argmax(1), []
    for c in range(len(SECTIONS)):
        tp = ((pred == c) & (y == c)).sum()
        scores.append(2 * tp / max(1, (pred == c).sum() + (y == c).sum()))
    return float(np.mean(scores))


def merge(weights, counts, rule):
    stack = np.stack(weights)
    # The median ignores how much data a peer claims to have, so a bad peer cannot buy influence.
    return np.median(stack, axis=0) if rule == "median" else np.average(stack, axis=0, weights=counts)


def block_hash(block):
    return hashlib.sha256(json.dumps({k: v for k, v in block.items() if k != "hash"}, sort_keys=True).encode()).hexdigest()


def verify_ledger(ledger):
    prev = "0" * 64
    for b in ledger:
        if b["prev"] != prev or b["hash"] != block_hash(b):
            return False
        prev = b["hash"]
    return True


def swarm_learn(sites, rounds=15, rule="mean", poisoned=(), seed=0):
    """sites: {name: (x, y)}. Returns the merged weights and a hash-chained ledger of every round."""
    names, w, ledger, prev = sorted(sites), np.zeros((DIM, len(SECTIONS))), [], "0" * 64
    for r in range(rounds):
        # Every peer can work out the leader from the last block, so none is in charge for good.
        leader = names[int(prev, 16) % len(names)] if r else names[0]
        updates = []
        for i, n in enumerate(names):
            local = train(w, *sites[n], seed=seed + 1000 * r + i)
            updates.append(w - 5 * (local - w) if n in poisoned else local)
        w = merge(updates, [len(sites[n][1]) for n in names], rule)
        block = {"round": r, "leader": leader, "rule": rule, "prev": prev,
                 "updates": {n: hashlib.sha256(u.tobytes()).hexdigest() for n, u in zip(names, updates)},
                 "merged": hashlib.sha256(w.tobytes()).hexdigest()}
        block["hash"] = prev = block_hash(block)
        ledger.append(block)
    return w, ledger


def experiment(rounds=15, seed=0):
    raw = {n: dataset(d.split()) for n, d in SITES.items()}
    seen = frozenset(t for texts, _, _ in raw.values() for t in texts)
    _, tx, ty = dataset(TEST, exclude=seen)  # generics share boilerplate; drop sentences seen in training
    sites = {n: (x, y) for n, (_, x, y) in raw.items()}
    zero = np.zeros((DIM, len(SECTIONS)))
    allx, ally = np.concatenate([x for x, _ in sites.values()]), np.concatenate([y for _, y in sites.values()])
    bad = ("infection",)

    def f1(w):
        return round(macro_f1(w, tx, ty), 3)
    w, ledger = swarm_learn(sites, rounds, seed=seed)
    return {
        "test_sentences": len(ty), "train_sentences": {n: len(y) for n, (_, y) in sites.items()},
        "alone": {n: f1(train(zero, x, y, 2 * rounds, seed=seed)) for n, (x, y) in sites.items()},
        "swarm": f1(w), "pooled_data": f1(train(zero, allx, ally, 2 * rounds, seed=seed)),
        "one_bad_peer_mean": f1(swarm_learn(sites, rounds, "mean", bad, seed)[0]),
        "one_bad_peer_median": f1(swarm_learn(sites, rounds, "median", bad, seed)[0]),
        "ledger_valid": verify_ledger(ledger), "leaders": [b["leader"] for b in ledger]}
