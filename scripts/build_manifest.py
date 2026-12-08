"""Extract every ionic step from the archived antiperovskite VASP runs.

Reads vasprun.xml.gz directly from the research repo archive (read-only),
verifies each file's SHA-256 against archive/manifest.json, and writes:
  data/frames.jsonl  one record per ionic step (structure, energies, forces, stress, QC)
  data/runs.csv      one row per run (settings, frame counts, QC flags)
Stdlib only.

Usage: python scripts/build_manifest.py --repo "<path to Perovskite DFT Presentation/repository>"
"""
import argparse, csv, gzip, hashlib, json, re, sys
import xml.etree.ElementTree as ET
from pathlib import Path

# Run directories excluded from the dataset (not production DFT for this chemistry,
# or known-bad settings). Matched against the path relative to archive/vasp_work.
EXCLUDE = re.compile(r"uspex|cu_test|cu_smoketest|_wrong_potcar|encut_conv|kpoint_conv|"
                     r"/eos|/bands|/dos|concurrency_test|kconv_check|test_oneapi")


def sha256_gz(path):
    h = hashlib.sha256()
    with gzip.open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_list(el):
    return [float(x) for x in el.text.split()]


def varray(el):
    return [text_list(v) for v in el.findall("v")]


def parse_vasprun(path):
    with gzip.open(path, "rb") as f:
        root = ET.parse(f).getroot()  # files are small enough to parse whole

    incar = {}
    for i in root.find("incar"):
        incar[i.get("name")] = (i.text or "").strip()
    params = {}
    for i in root.iter("i"):
        if i.get("name") in ("ENCUT", "PREC", "ISPIN", "NELM", "ISMEAR", "SIGMA", "IVDW",
                             "ISIF", "IBRION", "NSW", "EDIFF", "GGA", "POTIM"):
            params.setdefault(i.get("name"), (i.text or "").strip())
    params.update({k: v for k, v in incar.items() if k in params or k in ("IVDW", "GGA", "METAGGA")})

    kp = root.find("kpoints/generation")
    kmesh = " ".join(kp.find("v[@name='divisions']").text.split()) if kp is not None and kp.find("v[@name='divisions']") is not None else "explicit"
    nkpts = len(root.find("kpoints/varray[@name='kpointlist']").findall("v"))

    species = [rc.findall("c")[0].text.strip() for rc in root.find("atominfo/array[@name='atoms']/set").findall("rc")]
    titels = [rc.findall("c")[4].text.strip() for rc in root.find("atominfo/array[@name='atomtypes']/set").findall("rc")]

    nelm = int(float(params.get("NELM", 60)))
    frames = []
    for calc in root.findall("calculation"):
        st = calc.find("structure")
        en = calc.find("energy")
        if st is None or en is None or calc.find("varray[@name='forces']") is None:
            continue  # truncated live snapshot
        e = {x.get("name"): float(x.text) for x in en.findall("i")}
        stress = calc.find("varray[@name='stress']")
        nscf = len(calc.findall("scstep"))
        frames.append({
            "cell": varray(st.find("crystal/varray[@name='basis']")),
            "frac": varray(st.find("varray[@name='positions']")),
            "forces": varray(calc.find("varray[@name='forces']")),
            "stress_kbar": varray(stress) if stress is not None else None,
            "e_free": e.get("e_fr_energy"),
            "e_sigma0": e.get("e_0_energy"),
            "n_scf": nscf,
            "scf_converged": nscf < nelm,
        })
    return dict(species=species, titels=titels, params=params, kmesh=kmesh, nkpts=nkpts,
                frames=frames, nelm=nelm)


def formula(species):
    from collections import Counter
    c = Counter(species)
    return "".join(f"{el}{n if n > 1 else ''}" for el, n in sorted(c.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data"))
    a = ap.parse_args()
    repo = Path(a.repo)
    man = {f["archive"]: f for f in json.load(open(repo / "archive/manifest.json"))["files"]}
    out = Path(a.out); out.mkdir(exist_ok=True)
    base = repo / "archive/vasp_work"

    runs = []
    with open(out / "frames.jsonl", "w") as fj:
        for p in sorted(base.rglob("vasprun.xml.gz")):
            rel = p.parent.relative_to(base).as_posix()
            row = {"run": rel}
            if EXCLUDE.search("/" + rel):
                row["status"] = "excluded_by_rule"; runs.append(row); continue
            key = p.relative_to(repo).as_posix()
            m = man.get(key)
            if m is None:
                row["status"] = "not_in_manifest"; runs.append(row); continue
            if sha256_gz(p) != m["sha256"]:
                row["status"] = "checksum_mismatch"; runs.append(row); continue
            row["live_snapshot"] = bool(m.get("source_changed_during_copy"))
            try:
                d = parse_vasprun(p)
            except ET.ParseError as e:
                row["status"] = f"xml_parse_error"; runs.append(row); continue
            pr = d["params"]
            row.update(status="ok", formula=formula(d["species"]), natoms=len(d["species"]),
                       n_frames=len(d["frames"]),
                       n_scf_unconverged=sum(not f["scf_converged"] for f in d["frames"]),
                       ENCUT=pr.get("ENCUT"), PREC=pr.get("PREC"), ISPIN=pr.get("ISPIN"),
                       ISMEAR=pr.get("ISMEAR"), SIGMA=pr.get("SIGMA"), IVDW=pr.get("IVDW", ""),
                       GGA=pr.get("GGA", ""), ISIF=pr.get("ISIF"), IBRION=pr.get("IBRION"),
                       NSW=pr.get("NSW"), kmesh=d["kmesh"], nkpts=d["nkpts"],
                       potcars=";".join(d["titels"]))
            runs.append(row)
            for i, f in enumerate(d["frames"]):
                fj.write(json.dumps({"run": rel, "step": i, "species": d["species"], **f}) + "\n")
            print(f"{row['n_frames']:6d}  {rel}", file=sys.stderr)

    cols = sorted({k for r in runs for k in r}, key=lambda k: (k not in ("run", "status", "formula"), k))
    with open(out / "runs.csv", "w", newline="") as fc:
        w = csv.DictWriter(fc, fieldnames=cols); w.writeheader(); w.writerows(runs)
    ok = [r for r in runs if r["status"] == "ok"]
    print(f"runs: {len(runs)} total, {len(ok)} ok, frames: {sum(r['n_frames'] for r in ok)}", file=sys.stderr)


if __name__ == "__main__":
    main()
