"""RingLens command line (open this file in PyCharm and press Run, or use a terminal).

    python run.py info                      environment check
    python run.py test                      unit, differential, statistical and security tests
    python run.py all                       historical study (profile real): checks the real reference segment,
                                            runs 15 seeds of every experiment, evaluates on the real segment,
                                            writes every table and figure
    python run.py report                    rebuild historical tables and figures from stored results
    python run.py all --profile confirmatory_g0  frozen G0 simulation campaign (20 replicates)
    python run.py all --profile confirmatory_g1  frozen G1 simulation campaign (20 replicates)
    python run.py confirmatory-summary      recompute the primary paired AP analysis without training
    python run.py external --generator g0 --seeds 40  five-window structural audit
    python run.py chain                     evaluation on the real reference segment alone
    python run.py smoke                     the whole study in miniature (minutes, CPU is enough)
    python run.py all --profile paper       the same study with the base simulator (optional comparison)
    python run.py chain --mock              the real-data path against a local stand-in node (installation check)
    python run.py fetch --start 3824520 --blocks 2160 [--url http://127.0.0.1:18081]
                                            read a segment of the real chain from a node into cache/
    python run.py locate --labels data/labels.csv   block heights of labeled transactions (to choose --start)
    python run.py explain --seed 0          print grounded analyst reports for a few alerts

The historical real reference segment ([real] start, blocks, sha256 and doi in config.toml) must be in cache/
for the default real-profile ``all`` or ``chain`` without a node (not for the confirmatory simulations): download it from https://doi.org/10.5281/zenodo.25367250 (REPRODUCIBILITY.md,
section 5).  Every output is written under the project
root: results/, tables/, figures/ (and cache/).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

LOCAL_NODE = "http://127.0.0.1:18081"   # used only when a segment is not in cache/ yet and --url is not given


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def segment_of(cfg: dict, start: int | None, blocks: int | None) -> tuple[int, int, str]:
    """First height, length and expected SHA-256 of the segment to evaluate.  Without --start and --blocks it
    is the reference segment of the configuration; the SHA-256 is known only for that one."""
    rc = cfg["real"]
    ref_start, ref_blocks = int(rc.get("start", 0)), int(rc.get("blocks", 2160))
    s = ref_start if start is None else int(start)
    n = ref_blocks if blocks is None else int(blocks)
    expected = str(rc.get("sha256", "")).strip().lower() if (s, n) == (ref_start, ref_blocks) else ""
    return s, n, expected


def check_segment(cache: Path, start: int, blocks: int, expected: str, doi: str = "") -> str | None:
    """None when the stored segment is present and, if its SHA-256 is known, intact; otherwise what to do."""
    path = cache / f"chain_{start}_{blocks}.npz"
    where = f"https://doi.org/{doi}" if doi else "the published record"
    if not path.exists():
        return (f"the real segment {path.name} is not in cache/.\n"
                f"  Reviewers: download it from {where} and copy it into cache/ (REPRODUCIBILITY.md, section 5).\n"
                f"  Authors: read it from a node with  python run.py fetch --start {start} --blocks {blocks}")
    if not expected:
        print(f"note: no SHA-256 is recorded for {path.name} in config.toml ([real] sha256); its integrity is not checked")
        return None
    digest = sha256_of(path)
    if digest != expected:
        return (f"{path.name} does not match the published segment:\n"
                f"  expected SHA-256 {expected}\n  found            {digest}\n"
                f"  Download it again from {where} (REPRODUCIBILITY.md, section 5).")
    print(f"real segment {path.name}: SHA-256 verified")
    return None


def clear_chain_outputs(tables: Path, figures: Path) -> None:
    """Remove the tables and figures of an earlier real-chain run, so that a table this run does not write
    (for example C3 to C5 without ground truth) is never mistaken for one of its results."""
    for folder in (tables, figures):
        for old in folder.glob("C[0-9]_*"):
            old.unlink()


def evaluate_chain(args: argparse.Namespace, config: dict, profile_name: str) -> int:
    """The real-chain part of the study: check the stored segment (unless a node is given), evaluate on it and
    write its tables.  Returns the exit code."""
    from ringlens import engine, report
    seg_start, seg_blocks, seg_sha = segment_of(config, args.start, args.blocks)
    if args.url is None:                                  # no node: the stored segment is required
        issue = check_segment(engine.DIRS["cache"], seg_start, seg_blocks, seg_sha, str(config["real"].get("doi", "")))
        if issue:
            print(issue)
            return 1
    clear_chain_outputs(engine.DIRS["tables"], engine.DIRS["figures"])
    result = engine.chain_run(args.url or LOCAL_NODE, seg_start, seg_blocks, args.labels, args.spends, profile_name,
                              False, args.sim_seeds)
    written = report.chain_report(result)
    gt = result["ground_truth"]
    print(f"segment {seg_start} + {seg_blocks} blocks: {result['segment']['n_tx']} transactions | labeled: "
          f"{gt['labels_matched']} | known spends: {gt['spends_matched']} | models: {result['trained']}")
    print("written: results/chain_summary.json, results/chain_scores.csv, "
          + ", ".join(f"tables/{t}.md" for t in written["tables"]))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="run.py", description="RingLens study runner")
    ap.add_argument("command", choices=["test", "smoke", "all", "report", "fetch", "chain", "locate", "explain", "info", "external", "stagenet", "documentary", "stagenet-extended", "documentary-summary", "stagenet-relational", "confirmatory-summary"])
    ap.add_argument("--profile", default=None,
                    help="configuration profile in config.toml (default: real; primary: confirmatory_g0 / confirmatory_g1)")
    ap.add_argument("--generator", choices=["g0", "g1"], default="g0")
    ap.add_argument("--seeds", type=int, default=None, help="override the number of replicates")
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of experiments, e.g. --only main era; add chain to include the real-chain evaluation")
    ap.add_argument("--url", default=None, help="monerod RPC address, only to read a segment that is not in cache/ yet")
    ap.add_argument("--start", type=int, default=None, help="first block height (default: the reference segment)")
    ap.add_argument("--blocks", type=int, default=None, help="number of blocks (default: the reference segment)")
    ap.add_argument("--labels", default=None, help="CSV with txid,label[,typology,campaign]")
    ap.add_argument("--spends", default=None,
                    help="CSV with txid,input_index,real_global_index or key_image,real_global_index")
    ap.add_argument("--sim-seeds", type=int, default=None, help="simulated chains to train on for a chain run")
    ap.add_argument("--mock", action="store_true", help="serve a simulated chain through a local stand-in node")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    if a.command == "test":
        import pytest
        return int(pytest.main(["-q", str(ROOT / "tests")]))

    from ringlens import engine, report
    engine.ensure_dirs()
    cache, tables, figures = engine.DIRS["cache"], engine.DIRS["tables"], engine.DIRS["figures"]

    if a.command == "confirmatory-summary":
        print(engine.confirmatory_summary())
        return 0
    if a.command == "stagenet-relational":
        print(engine.stagenet_relational())
        return 0
    if a.command == "stagenet-extended":
        print(engine.stagenet_extended(5 if a.seeds is None else a.seeds))
        return 0
    if a.command == "documentary-summary":
        print(engine.documentary_summary())
        return 0
    if a.command == "stagenet":
        print(engine.stagenet_evaluation())
        return 0
    if a.command == "documentary":
        print(engine.documentary_audit(a.url or LOCAL_NODE))
        return 0
    if a.command == "external":
        print(engine.external_fidelity(40 if a.seeds is None else a.seeds, a.generator))
        return 0
    if a.command == "info":
        cfg = engine.load_config(a.profile or "real")
        print("project root:", ROOT)
        print("torch available:", engine.HAS_TORCH, "| device:", engine.pick_device(cfg["train"]["device"]))
        start, blocks, expected = segment_of(cfg, None, None)
        stored = (cache / f"chain_{start}_{blocks}.npz").exists()
        print(f"real reference segment: {start} + {blocks} blocks | in cache/: {stored} | "
              f"SHA-256 recorded: {bool(expected)}")
        print("configuration:", cfg)
        return 0
    if a.command in ("smoke", "all"):
        profile = a.profile or ("smoke" if a.command == "smoke" else "real")
        cfg = engine.load_config(profile)
        with_chain = bool(cfg["real"].get("required", False)) and (a.only is None or "chain" in a.only)
        if with_chain and a.url is None:                  # checked first: the study takes hours
            start, blocks, expected = segment_of(cfg, a.start, a.blocks)
            problem = check_segment(cache, start, blocks, expected, str(cfg["real"].get("doi", "")))
            if problem:
                print(problem)
                print(f"the study (profile {profile}) needs the real segment; nothing was run")
                return 1
        only = None if a.only is None else [e for e in a.only if e != "chain"]
        if only is None or only:
            path = engine.run(profile, only, a.seeds)
            made = {"tables": [], "figures": []} if profile.startswith("confirmatory") else report.build(profile)
            print(f"results: {path.relative_to(ROOT)} | tables: {len(made['tables'])} | figures: {len(made['figures'])}")
        return evaluate_chain(a, cfg, profile) if with_chain else 0
    if a.command == "report":
        if (a.profile or "").startswith("confirmatory"):
            print("Use the confirmatory JSONL directly; legacy tables are preserved.")
            return 1
        made = report.build(a.profile or "real")
        print(f"tables: {len(made['tables'])} | figures: {len(made['figures'])}")
        return 0
    if a.command == "fetch":
        try:
            m = engine.fetch_segment(a.blocks or 720, a.url, a.start, a.profile or "real")
        except RuntimeError as e:
            print(f"fetch stopped: {e}")
            return 1
        print(f"stored cache/{m['file']}: {m['transactions']} transactions, ring size {m['ring_size']}, "
              f"blocks {m['start']} to {m['end']}")
        print(f"sha256 {m['sha256']} (also in cache/{m['file'][:-4]}.json)")
        print(f"next: python run.py chain --start {m['start']} --blocks {m['blocks']}")
        return 0
    if a.command == "chain":
        if a.mock:
            if a.profile == "real":
                print("--mock needs a profile without chain history (the stand-in node cannot serve older outputs): "
                      "use the default or --profile paper")
                return 1
            profile = a.profile or "paper"
            clear_chain_outputs(tables, figures)
            out = engine.chain_run(None, 0, a.blocks or 2160, a.labels, a.spends, profile, True, a.sim_seeds)
            made = report.chain_report(out)
            print("stand-in segment (an installation check, not a result): "
                  f"{out['segment']['n_tx']} transactions | written: " + ", ".join(f"tables/{t}.md" for t in made["tables"]))
            return 0
        profile = a.profile or "real"
        return evaluate_chain(a, engine.load_config(profile), profile)
    if a.command == "locate":
        from ringlens import data
        if not a.labels and not a.spends:
            print("give --labels and/or --spends")
            return 1
        tx_hashes: list[str] = []
        for path, layouts in ((a.labels, data.LABEL_LAYOUTS), (a.spends, data.SPEND_LAYOUTS)):
            if path:
                rows, layout = data.read_table(path, layouts)
                if layout[0] == "key_image":
                    print(f"{path}: rows given by key image cannot be located by hash; use txid,input_index")
                    continue
                tx_hashes += [r["txid"].lower() for r in rows]
        heights = data.locate_txs(a.url or LOCAL_NODE, sorted(set(tx_hashes)))
        found = sorted(h for h in heights.values() if h >= 0)
        print(f"{len(found)} of {len(set(tx_hashes))} transactions found on the node")
        if found:
            lo, hi = found[0], found[-1]
            print(f"heights {lo} .. {hi}: use --start {max(lo - 720, 0)} --blocks {hi - lo + 1441}")
            if hi - lo > 30 * 720:
                print("the cases span more than a month: consider one chain run per group of nearby cases")
        return 0
    if a.command == "explain":
        import numpy as np

        from ringlens import data, rag, sim
        cfg = engine.load_config(a.profile or "smoke")
        b = data.build(sim.simulate(sim.SimConfig(seed=1000 + a.seed, **engine.sim_kwargs(cfg))))
        f = engine.fit_any("ringlens" if engine.HAS_TORCH else "hgb", b, a.seed, cfg)
        if f is None:
            print("no model could be trained")
            return 1
        raw = f.raw(b)
        p, tr = f.prob(raw["logit"]), b["split"] == data.SPLIT_TRAIN
        mem = rag.CaseMemory(raw["z"].shape[1]).add(raw["z"][tr], b["y"][tr], b["typology"][tr], np.flatnonzero(tr))
        test = np.flatnonzero(b["split"] == data.SPLIT_TEST)
        for i in test[np.argsort(-p[test])[:3]]:
            r = rag.explain(b, int(i), float(p[i]), f.cal["pi"], 0.01, mem, raw["z"], raw["q"])
            print(
                r["report"],
                f"\n[grounded: {r['check']['ok']} | true label: {int(b['y'][i]):d}]\n",
            )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
