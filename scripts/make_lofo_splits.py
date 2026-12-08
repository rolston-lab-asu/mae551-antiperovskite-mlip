"""Leave-one-chemical-family-out (LOFO) splits, protocol report/preprint/LOFO_PROTOCOL.md (v4).
Reuses make_splits.py (to_atoms, reduced_label, rules). For fold F: every frame of F's compositions = held-out test; all other
compositions follow the course rule (statics -> seen test; runs <5 frames -> pool; else first 70% pool / next 10% gap / last 20% seen test);
the course-held-out families other than F therefore ENTER the pool. AIMD excluded. Nested composition-stratified budgets
(round-robin one frame per composition per pass), 10% validation drawn inside each budget set, exactly as make_splits.py.
Writes data/splits/lofo/<fold>/{id_test (seen test),ood_test (held-out family),heldout_matched}.xyz, seed<s>/n<b>/{train,valid}.xyz, frame_ids.csv, and
data/splits/lofo/manifest.json (counts + acceptance checks). Run twice and compare hashes (check 15). Usage: python scripts/make_lofo_splits.py
"""
import csv, hashlib, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from ase.io import write
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_splits import to_atoms, reduced_label  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/splits/lofo"
FMIN = 1e-3
BUDGETS, SEEDS = [200, 1600], [0, 1, 2]
FAMILIES = {
 "F1": ["Na3OCl", "Na3OBr", "Na3OI", "Na3OF"],
 "F5": ["Li3OCl", "Li3OBr", "Li3OI"],
 "F7": ["K2OHCl", "K2OHBr", "K2OHI"],
 "F8": ["Na2OHCl", "Na2OHBr", "Na2OHI"],
 "F9": ["Na2O3HN", "Na2O4HN", "Na2OH3N", "Na2OH5B", "Na2OHBF4", "Na2OHCN", "Na3O2H", "Na3O2SN", "Na3O3N", "Na3O3SN", "Na3O4N",
        "Na3OBF4", "Na3OCN", "Na3OH", "Na3OH2N", "Na3OH4B", "Na3SBF4"],
 "F10": ["Na3OSCN", "Na3S2CN", "Na2OSHCN"],
}
OTHER_FAMILIES = {  # not run as folds, but part of the 45 target compositions (explicit, mutually exclusive)
 "F2": ["Na3SCl", "Na3SBr", "Na3SI"], "F3": ["Na3SeCl", "Na3SeBr", "Na3SeI"], "F4": ["Na3TeCl", "Na3TeBr", "Na3TeI"],
 "F6": ["K3OCl", "K3OBr", "K3OI"],
}
REFS = {"K2O", "KBr", "KCl", "KI", "KOH", "Li2O", "LiBr", "LiCl", "LiI", "Na2O", "Na2S", "Na2Se", "Na2Te", "NaBF4", "NaBr", "NaCN",
        "NaCl", "NaF", "NaH", "NaH2N", "NaH4B", "NaI", "NaO2N", "NaO3N", "NaOH", "NaSCN"}
EXPECT = {  # regression targets from the fold audit (pool, matched force frames, reactions)
 "F1": (4661, 0, 4), "F5": (4665, 0, 3), "F7": (4255, 123, 0), "F8": (4183, 146, 3), "F9": (1833, 841, 17), "F10": (4086, 175, 3)}


def fmax(a): return float(np.linalg.norm(a.arrays["REF_forces"], axis=1).max())


def load():
    by = defaultdict(list)
    for line in open(ROOT / "data/frames.jsonl"):
        fr = json.loads(line)
        if "aimd" in fr["run"]:
            continue
        by[fr["run"]].append(fr)
    return by


def reaction_runs():
    ds = json.load(open(ROOT / "external/reaction_benchmark/prepared/dataset.json"))
    rx = ds["selection"]["reactions"]
    runs = set(); prods = Counter()
    for r in rx:
        for st in [r["candidate_stage"]] + [p["stage"] for p in r["products"]]:
            runs.add(st.replace("vasp_work/", "", 1))
        for p in r["products"]: prods[p["formula"]] += 1
    return rx, runs, prods


def build(by, fam, comps):
    comps = set(comps); pool, seen, held, gap = [], [], [], 0
    for run, frs in sorted(by.items()):
        frs = sorted(frs, key=lambda f: f["step"]); ats = [to_atoms(f) for f in frs]
        if ats[0].info["comp"] in comps:
            held += ats; continue
        n = len(ats)
        if n == 1: seen += ats; continue
        if n < 5: pool += ats; continue
        i70, i80 = int(round(.7 * n)), int(round(.8 * n))
        pool += ats[:i70]; gap += i80 - i70; seen += ats[i80:]
    # matched held-out frames: statics kept, last 20% of runs with >=5 frames, shorter runs dropped
    br = defaultdict(list)
    for a in held: br[a.info["run"]].append(a)
    matched = []
    for run, ats in br.items():
        ats.sort(key=lambda a: int(a.info["step"])); n = len(ats)
        if n == 1: matched += ats
        elif n >= 5: matched += ats[int(round(.8 * n)):]
    return pool, seen, held, matched, gap


def budgets(pool, seed):
    rng = random.Random(seed); groups = defaultdict(list)
    for i, at in enumerate(pool): groups[at.info["comp"]].append(i)
    for g in groups.values(): rng.shuffle(g)
    comps = sorted(groups); rng.shuffle(comps); order = []
    while any(groups.values()):
        for c in comps:
            if groups[c]: order.append(groups[c].pop())
    res = {}
    for b in BUDGETS:
        sub = [pool[i] for i in order[:b]]
        r2 = random.Random(1000 + seed); perm = list(range(len(sub))); r2.shuffle(perm)
        nval = max(5, len(sub) // 10)
        res[b] = ([sub[i] for i in perm[nval:]], [sub[i] for i in perm[:nval]])
    return res


def fid(a): return f"{a.info['run']}:{int(a.info['step'])}"


def main():
    by = load(); rx, rx_runs, prods = reaction_runs()
    targets = [c for v in {**FAMILIES, **OTHER_FAMILIES}.values() for c in v]
    allc = {reduced_label(fr[0]["species"]) for fr in by.values()}
    checks = {"c1_six_predetermined_families": sorted(FAMILIES) == ["F1", "F10", "F5", "F7", "F8", "F9"],
              "c6_all_71_accounted": (len(targets) == len(set(targets)) == 45 and not set(targets) & REFS and set(targets) | REFS == allc and len(allc) == 71),
              "c7_family_ref_mappings_exclusive": len(REFS) == 26}
    manifest = {"budgets": BUDGETS, "seeds": SEEDS, "folds": {}}
    OUT.mkdir(parents=True, exist_ok=True)
    for fam, comps in FAMILIES.items():
        pool, seen, held, matched, gap = build(by, fam, comps)
        d = OUT / fam; d.mkdir(exist_ok=True)
        write(d / "id_test.xyz", seen); write(d / "ood_test.xyz", held); write(d / "heldout_matched.xyz", matched)
        ids = [(fid(a), "pool") for a in pool] + [(fid(a), "seen_test") for a in seen] + [(fid(a), "heldout") for a in held]
        with open(d / "frame_ids.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["frame_id", "partition"]); w.writerows(ids)
        pool_ids = {fid(a) for a in pool}; held_ids = {fid(a) for a in held}; seen_ids = {fid(a) for a in seen}
        info = {"pool": len(pool), "seen_test": len(seen), "heldout": len(held), "heldout_matched": len(matched), "gap_dropped": gap,
                "heldout_force_frames_all": sum(fmax(a) > FMIN for a in held), "matched_force_frames": sum(fmax(a) > FMIN for a in matched),
                "n_reactions_in_family": sum(any(c == p["formula"] for p in []) for c in comps)}
        # reactions per family: candidate formula in the reaction list, mapped by frame composition of its candidate run
        fam_runs = {a.info["run"] for a in held}
        info["n_reactions_in_family"] = sum(1 for r in rx if r["candidate_stage"].replace("vasp_work/", "", 1) in fam_runs)
        ok = {"c2_family_absent_from_train_valid": not (pool_ids & held_ids),
              "c3_other_heldout_enter_pool": (fam == "F5" or any(a.info["comp"] in ("K2OHCl", "K2OHBr", "K2OHI") for a in pool)) if fam != "F7" else any(a.info["comp"] in ("Na3OSCN", "Na3S2CN", "Na2OSHCN") for a in pool),
              "c4_reaction_statics_not_in_pool": not ({a.info["run"] for a in pool} & rx_runs),
              "c5_no_aimd": not any("aimd" in a.info["run"] for a in pool + seen + held),
              "c12_no_duplicate_ids": len(pool_ids) == len(pool) and len(seen_ids) == len(seen) and not (pool_ids & seen_ids) and not (seen_ids & held_ids),
              "c8_budgets_available": len(pool) >= max(BUDGETS)}
        e = EXPECT[fam]
        ok["regression_vs_audit"] = (len(pool), info["matched_force_frames"], info["n_reactions_in_family"]) == e
        info["regression_got"] = [len(pool), info["matched_force_frames"], info["n_reactions_in_family"]]; info["regression_expected"] = list(e)
        sub = {}
        for s in SEEDS:
            bd = budgets(pool, s); prev = None
            for b, (tr, va) in bd.items():
                dd = d / f"seed{s}" / f"n{b}"; dd.mkdir(parents=True, exist_ok=True)
                write(dd / "train.xyz", tr); write(dd / "valid.xyz", va)
                tid = {fid(a) for a in tr}; vid = {fid(a) for a in va}
                refs_train = sorted({a.info["comp"] for a in tr} & REFS)
                sub[f"seed{s}_n{b}"] = {"train": len(tr), "valid": len(va), "n_compositions": len({a.info["comp"] for a in tr + va}),
                                        "refs_in_train": len(refs_train), "refs_in_pool": len({a.info["comp"] for a in pool} & REFS)}
                ok[f"seed{s}_n{b}_disjoint_and_from_pool"] = (not (tid & vid)) and (tid | vid) <= pool_ids and not ((tid | vid) & held_ids)
                ok[f"seed{s}_n{b}_nested"] = prev is None or prev <= (tid | vid)   # n200 set contained in n1600 set
                prev = tid | vid
        info["subsets"] = sub; info["checks"] = ok
        manifest["folds"][fam] = info
    h = hashlib.sha256()
    for p in sorted(OUT.rglob("*.xyz")): h.update(p.read_bytes())
    manifest["sha256_all_xyz"] = h.hexdigest(); manifest["global_checks"] = checks
    json.dump(manifest, open(OUT / "manifest.json", "w"), indent=1)
    TRACK = ROOT / "data/split_def/lofo"; TRACK.mkdir(parents=True, exist_ok=True)   # small tracked copy (data/splits is gitignored)
    json.dump(manifest, open(TRACK / "manifest.json", "w"), indent=1)
    for fam in FAMILIES:
        (TRACK / fam).mkdir(exist_ok=True); (TRACK / fam / "frame_ids.csv").write_bytes((OUT / fam / "frame_ids.csv").read_bytes())
    bad = [(f, k) for f, i in manifest["folds"].items() for k, v in i["checks"].items() if not v] + [("global", k) for k, v in checks.items() if not v]
    print("sha256", manifest["sha256_all_xyz"][:16]); print("FAILED CHECKS:", bad if bad else "none")
    for f, i in manifest["folds"].items(): print(f, {k: i[k] for k in ("pool", "seen_test", "heldout", "heldout_matched", "matched_force_frames", "n_reactions_in_family")}, i["regression_got"], i["regression_expected"])


if __name__ == "__main__":
    main()
