"""Print markdown tables for results/audit_a/README.md from the saved audit JSON files."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from audit_tasks import summarise  # noqa: E402

OUT = Path("results/audit_a")


def final_table(which, rows=None):
    d = json.loads((OUT / f"final_{which}.json").read_text())
    res = {s: r for s, r in d["per_seq"].items()}
    names = [n for n in next(iter(res.values())) if not n.startswith("_")]
    S = summarise(res, names)
    fams = {}
    for n in names:
        fams.setdefault(n.split("|s")[0] if "|s" in n and n.split("|s")[-1].isdigit() else n, []).append(n)
    lines = ["| setting | ghosts removed (moved-object ghosts) | unseen recall drop (pp) | ghost ratio (A1) | moved ghosts per mover voxel | equal-weight score (A1) | conservative OK |",
             "|---|---|---|---|---|---|---|"]
    out = {}
    for f, ns in fams.items():
        if rows and f not in rows:
            continue
        v = {k: [S[n][k] for n in ns] for k in ("removal", "drop", "ghost_ratio", "ghost_moved_per_mover", "obj_equal")}
        pm = lambda a, fmt: (fmt % np.mean(a)) + ("" if len(a) == 1 else " ± " + (fmt % np.std(a)))  # noqa: E731
        out[f] = {k: float(np.mean(a)) for k, a in v.items()}
        lines.append(f"| {f} | {pm(np.multiply(v['removal'], 100), '%.0f%%')} | {pm(np.multiply(v['drop'], 100), '%.1f')} | "
                     f"{pm(v['ghost_ratio'], '%.3f')} | {pm(v['ghost_moved_per_mover'], '%.3f')} | {pm(v['obj_equal'], '%.3f')} | "
                     f"{'yes' if np.mean(v['drop']) <= 0.02 else 'no'} |")
    return "\n".join(lines), out


if __name__ == "__main__":
    t, _ = final_table(sys.argv[1])
    print(t)
