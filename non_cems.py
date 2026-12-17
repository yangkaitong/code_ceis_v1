"""Hierarchical matching and paired bootstrap for non-CEMS emission sources.

Reference implementation of the proposed procedure, not the original CEIS software.
Python >=3.10, NumPy >=1.22.  Try: python non_cems.py --demo
See README.md for units, assumptions and limitations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from contextlib import ExitStack
from pathlib import Path

import numpy as np

POLLUTANTS = ("PM", "SO2", "NOx")
UNIT_FIELDS = ("unit_id plant_id status sector product process source_type "
               "combustion fuel material province region capacity capacity_unit "
               "product_unit control_PM control_SO2 control_NOx").split()
HOUR_FIELDS = "unit_id timestamp pollutant concentration_mg_Nm3 specific_gas_Nm3_per_unit".split()
TARGET_FIELDS = "unit_id month activity".split()
FILES = ("units.csv", "hourly.csv", "activity.csv", "rules.json")
LEVELS = (
    "same province", "same region", "nationwide", "adjacent capacity",
    "adjacent month", "comparable process, same control",
    "same process, equivalent control", "both relaxations allowed",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, label, positive=False):
    x = float(value)
    require(math.isfinite(x) and (x > 0 if positive else x >= 0),
            f"Invalid {label}: {value!r}")
    return x


def read_rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        require(len(set(names)) == len(names) and set(fields) <= set(names),
                f"{path.name}: required unique columns {fields}")
        for line, row in enumerate(reader, 2):
            require(None not in row and all((row[k] or "").strip() for k in fields),
                    f"{path.name}:{line}: blank required field or excess columns")
            yield {k: row[k].strip() for k in fields}


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)


def read_units(path):
    units, provinces, plants, scales = {}, {}, {}, {}
    for u in read_rows(path, UNIT_FIELDS):
        uid = u["unit_id"]
        require(uid not in units, f"Duplicate unit_id {uid}")
        require(u["status"] in {"CEMS", "non-CEMS"}, f"{uid}: invalid status")
        require(u["combustion"] in {"0", "1"}, f"{uid}: combustion must be 0 or 1")
        require(u["combustion"] != "1" or u["fuel"] != "NA",
                f"{uid}: combustion sources require primary fuel")
        require(provinces.setdefault(u["province"], u["region"]) == u["region"],
                f"{uid}: inconsistent region for province")
        require(plants.setdefault(u["plant_id"], u["province"]) == u["province"],
                f"{uid}: plant_id spans provinces")
        key = (u["sector"], u["product"])
        scale = (u["capacity_unit"], u["product_unit"])
        require(scales.setdefault(key, scale) == scale,
                f"{key}: harmonise capacity and activity units first")
        u["capacity"] = number(u["capacity"], uid + " rated capacity", True)
        units[uid] = u
    require(units, "Empty unit register")
    return units


def classify(units, rules):
    """Use supplied upper cut points, else empirical tertiles of registered units."""
    check = {"capacity_bins", "process_pairs", "control_pairs"}
    require(set(rules) == check, f"rules.json must have keys {sorted(check)}")
    require(all(isinstance(rules[k], list) for k in check), "Rules must contain arrays")
    manual = {}
    for spec in rules["capacity_bins"]:
        key = (spec["sector"], spec["product"])
        require(key not in manual, f"Duplicate bin definition for {key}")
        require(isinstance(spec["cuts"], list), "Capacity cuts must be a list")
        cuts = [number(v, "capacity cutoff", True) for v in spec["cuts"]]
        require(cuts == sorted(set(cuts)) and cuts, "Cuts must be strictly increasing")
        maximum = spec.get("max_capacity")
        if maximum is not None:
            maximum = number(maximum, "max_capacity", True)
            require(maximum > cuts[-1], "max_capacity must exceed the last cutoff")
        manual[key] = (spec["capacity_unit"], cuts, maximum)
    products = {(u["sector"], u["product"]) for u in units.values()}
    require(not (manual.keys() - products),
            f"Unknown product in capacity rules: {manual.keys() - products}")
    groups = defaultdict(list)
    for u in units.values():
        groups[u["sector"], u["product"], u["process"]].append(u)
    bins = []
    for (sector, product, process), group in sorted(groups.items()):
        scale = group[0]["capacity_unit"]
        if (sector, product) in manual:
            expected, cuts, maximum = manual[sector, product]
            require(expected == scale, f"Capacity unit mismatch for {product}")
            method = "supplied"
        else:
            vals = [u["capacity"] for u in group]
            cuts = np.quantile(vals, [1/3, 2/3], method="linear").tolist()
            maximum, method = None, "tertiles"
        for u in group:
            x = u["capacity"]
            require(maximum is None or x <= maximum, f"{u['unit_id']}: above class range")
            u["capacity_class"] = int(np.searchsorted(cuts, x, side="left")) + 1
        bins.append([sector, product, process, scale, method, json.dumps(cuts),
                     maximum, len(group)])
    return bins


def pair_set(rows, control=False):
    """Symmetric, explicit pairs only. No transitive closure."""
    pairs = set()
    for row in rows:
        require(isinstance(row, list) and len(row) == (5 if control else 4)
                and all(isinstance(v, str) and v.strip() for v in row),
                f"Invalid equivalence row {row}")
        if control:
            require(row[2] in POLLUTANTS, f"Unknown pollutant in {row}")
        pairs.add(tuple(row))
        pairs.add((*row[:-2], row[-1], row[-2]))
    return pairs


def fixed_key(u):
    # Use the literal NA for a truly inapplicable attribute, not for unknowns.
    return tuple(u[k] for k in ("sector", "product", "source_type", "combustion",
                                "fuel", "material", "product_unit", "capacity_unit"))


@lru_cache(maxsize=1024)
def month_index(month):
    t = datetime.strptime(month, "%Y-%m")
    require(month == t.strftime("%Y-%m"), f"Expected YYYY-MM, got {month}")
    return t.year * 12 + t.month - 1


@lru_cache(maxsize=20000)
def hour_slot(ts):
    stamp = datetime.strptime(ts, "%Y-%m-%d %H:%M")
    require(stamp.minute == 0 and ts == stamp.strftime("%Y-%m-%d %H:%M"),
            f"Expected YYYY-MM-DD HH:00 in local time, got {ts}")
    return ts[:7], (stamp.day - 1) * 24 + stamp.hour


def read_hours(path, units):
    """Each row is a QC-accepted pair from one pollutant, unit and operating hour."""
    grouped = {}
    for r in read_rows(path, HOUR_FIELDS):
        uid, p, ts = r["unit_id"], r["pollutant"], r["timestamp"]
        require(uid in units and units[uid]["status"] == "CEMS", f"Not monitored: {uid}")
        require(p in POLLUTANTS, f"Unknown pollutant {p}")
        month, slot = hour_slot(ts)
        key = (uid, p, month)
        # Bounded storage per unit-month avoids keeping a dictionary per observation.
        if key not in grouped:
            grouped[key] = np.full(31 * 24, np.nan)
        require(math.isnan(grouped[key][slot]), f"Duplicate hourly pair: {uid} {p} {ts}")
        c = number(r["concentration_mg_Nm3"], "concentration")
        v = number(r["specific_gas_Nm3_per_unit"], "specific gas volume", True)
        # Multiplication BEFORE resampling is exactly paired resampling for mean(C*V).
        ef = c * v / 1e6  # mg/Nm3 * Nm3/product unit -> kg/product unit
        require(math.isfinite(ef), f"Non-finite factor {key}")
        grouped[key][slot] = ef
    blocks, index = {}, defaultdict(list)
    for key in sorted(grouped):
        uid, p, month = key
        vals = grouped.pop(key)
        blocks[key] = vals[np.isfinite(vals)]
        index[fixed_key(units[uid]), p, month_index(month)].append(key)
    return blocks, index


def choose_pool(target, pollutant, month, units, index, process_pairs,
                control_pairs, minimum):
    """Choose first adequate tier. Tier 7 restores the original process rule."""
    m = month_index(month)
    group = fixed_key(target)
    secprod = (target["sector"], target["product"])
    ctl = "control_" + pollutant
    eligible = []
    for other_month in (m, m - 1, m + 1):
        for key in index.get((group, pollutant, other_month), ()):
            u = units[key[0]]
            distance = abs(u["capacity_class"] - target["capacity_class"])
            if distance > 1:
                continue
            proc = u["process"] == target["process"]
            tech = u[ctl] == target[ctl]
            if not proc and (*secprod, target["process"], u["process"]) not in process_pairs:
                continue
            if not tech and (*secprod, pollutant, target[ctl], u[ctl]) not in control_pairs:
                continue
            area = (1 if u["province"] == target["province"] else
                    2 if u["region"] == target["region"] else 3)
            start = max(area, 4 if distance else 1, 5 if other_month != m else 1)
            eligible.append((key, u["plant_id"], start, proc, tech))
    counts = []
    for level in range(1, 9):
        pool = [(key, pid) for key, pid, first, proc, tech in eligible
                if first <= level and (proc or level in (6, 8))
                and (tech or level in (7, 8))]
        count = len({pid for _, pid in pool})
        counts.append(count)
        if count >= minimum or level == 8:
            return level, sorted(pool), counts


def bootstrap(by_plant, repetitions, rng, weighting="pooled"):
    """Draw P plants, then n_j paired records per occurrence of plant j.

    The cluster draws are represented by multinomial counts. Repeated draws
    of the same plant receive independent hourly resamples. Bound RAM per batch.
    """
    require(weighting in ("pooled", "plant"), "Invalid weighting")
    arrays = [np.asarray(by_plant[j], dtype=float) for j in sorted(by_plant)]
    p = len(arrays)
    require(p and all(a.ndim == 1 and a.size for a in arrays), "Empty plant pool")
    out = np.empty(repetitions)
    sizes = np.array([len(a) for a in arrays], dtype=float)
    probs = np.full(p, 1.0 / p)
    step = max(1, min(512, 250_000 // p))
    for start in range(0, repetitions, step):
        b = min(step, repetitions - start)
        counts = rng.multinomial(p, probs, size=b)
        totals = np.zeros(b)
        for j, a in enumerate(arrays):
            dest = np.repeat(np.arange(b), counts[:, j])
            n = len(a)
            if n == 1:
                totals += counts[:, j] * a[0]
                continue
            # Each selected plant contributes its original number of paired records.
            chunk = max(1, 500_000 // n)
            for pos in range(0, len(dest), chunk):
                dest_batch = dest[pos:pos + chunk]
                draw = rng.integers(n, size=(len(dest_batch), n))
                values = a[draw].sum(axis=1)
                if weighting == "plant":
                    values /= n
                np.add.at(totals, dest_batch, values)
        out[start:start+b] = totals / (counts @ sizes if weighting == "pooled" else p)
    return out

def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def run(folder, outdir, minimum=5, repetitions=10_000, seed=2023, weighting="pooled",
        pollutants=POLLUTANTS, audit=False):
    folder, outdir = Path(folder), Path(outdir)
    require(minimum >= 1 and repetitions >= 2 and seed >= 0, "Invalid numeric options")
    require(weighting in ("pooled", "plant"), "Invalid weighting")
    require(pollutants and len(pollutants) == len(set(pollutants)) and
            set(pollutants) <= set(POLLUTANTS), "Invalid pollutant list")
    # Never remove or overwrite an existing run, including any private membership file.
    require(not outdir.exists() or not any(outdir.iterdir()), "Use a new or empty output folder")
    units = read_units(folder / "units.csv")
    rules = json.loads((folder / "rules.json").read_text(encoding="utf-8-sig"))
    classes = classify(units, rules)
    processes = pair_set(rules["process_pairs"])
    controls = pair_set(rules["control_pairs"], True)
    blocks, index = read_hours(folder / "hourly.csv", units)
    targets = {}
    for r in read_rows(folder / "activity.csv", TARGET_FIELDS):
        uid, month = r["unit_id"], r["month"]
        require(uid in units and units[uid]["status"] == "non-CEMS", f"Invalid target {uid}")
        month_index(month)
        require((uid, month) not in targets, f"Duplicate target {uid} {month}")
        targets[uid, month] = number(r["activity"], uid + " operating activity", True)
    require(targets, "No operating targets")
    outdir.mkdir(parents=True, exist_ok=True)
    write_csv(outdir / "capacity_classes.csv",
              ["sector", "product", "process", "capacity_unit", "method", "upper_cuts",
               "max_capacity", "registered_units"], classes)
    cache = {}
    coverage = defaultdict(Counter)
    with ExitStack() as stack:
        def writer(name, fields):
            f = stack.enter_context((outdir / name).open("w", encoding="utf-8-sig", newline=""))
            w = csv.writer(f)
            w.writerow(fields)
            return w
        results = writer("estimates.csv",
            ("unit_id plant_id sector product month pollutant product_unit activity "
             "capacity_class level status n_plants n_units n_pairs pool_id "
             "ef_kg_per_unit ef_sd ef_p025 ef_p975 relative_2sd_pct "
             "emissions_t emissions_p025_t emissions_p975_t").split())
        search = writer("matching_log.csv", ["unit_id", "month", "pollutant"] +
                        [f"plants_L{i}" for i in range(1, 9)])
        if audit:
            membership = writer("pool_members_private.csv",
                "pool_id donor_plant donor_unit pollutant donor_month n_pairs".split())
        for (uid, month), activity in sorted(targets.items()):
            u = units[uid]
            for p in pollutants:
                level, pool, counts = choose_pool(u, p, month, units, index, processes,
                                                  controls, minimum)
                search.writerow([uid, month, p] + counts + [None] * (8 - len(counts)))
                flag = ("met_threshold" if counts[-1] >= minimum else
                        "limited" if pool else "unmatched")
                coverage[u["sector"], p][flag] += 1
                base = [uid, u["plant_id"], u["sector"], u["product"], month, p,
                        u["product_unit"], activity, u["capacity_class"],
                        level if pool else None, flag, counts[-1],
                        len({key[0] for key, _ in pool}), sum(len(blocks[k]) for k, _ in pool)]
                if not pool:
                    results.writerow(base + [None] * 9)
                    continue
                # Identical pools share a summary. Stable seed independent of target ordering.
                signature = json.dumps([seed, pool], ensure_ascii=False, separators=(",", ":"))
                digest = hashlib.sha256(signature.encode()).hexdigest()
                if digest not in cache:
                    by_plant = defaultdict(list)
                    for key, pid in pool:
                        by_plant[pid].append(blocks[key])
                        if audit:
                            membership.writerow([digest, pid, *key, len(blocks[key])])
                    arrays = {pid: np.concatenate(v) for pid, v in by_plant.items()}
                    rng = np.random.default_rng(int(digest[:32], 16))
                    draws = bootstrap(arrays, repetitions, rng, weighting)
                    mu, sd = draws.mean(), draws.std(ddof=1)
                    lo, hi = np.quantile(draws, [0.025, 0.975])
                    cache[digest] = (mu, sd, lo, hi)
                mu, sd, lo, hi = cache[digest]
                # EF in kg/product unit, activity in unscaled product units, E in tonnes.
                mult = activity / 1000
                results.writerow(base + [digest, mu, sd, lo, hi,
                                         200 * sd / mu if mu else None,
                                         mu * mult, lo * mult, hi * mult])
    summary = []
    for (sector, p), counts in sorted(coverage.items()):
        n = sum(counts.values())
        summary.append([sector, p, n, counts["met_threshold"], counts["limited"],
                        counts["unmatched"], 100 * (n - counts["unmatched"]) / n])
    write_csv(outdir / "coverage.csv",
              "sector pollutant target_unit_months met_threshold limited unmatched matched_pct".split(),
              summary)
    metadata = dict(minimum_plants=minimum, bootstrap_repetitions=repetitions, seed=seed,
                    weighting=weighting, pollutants=list(pollutants), levels=LEVELS,
                    numpy=np.__version__, python=platform.python_version(),
                    synthetic_example=(folder / "SYNTHETIC.txt").exists(),
                    input_sha256={f: file_hash(folder / f) for f in FILES},
                    code_sha256=file_hash(Path(__file__)),
                    note="Conditional on selected pools and fixed activity. No inventory-wide interval.")
    (outdir / "settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return sum(row[5] for row in summary)


def make_demo(folder):
    """Generate synthetic records covering all eight tiers plus both fallback states."""
    folder = Path(folder)
    require(not folder.exists() or not any(folder.iterdir()), "Use an empty demo input folder")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SYNTHETIC.txt").write_text("Illustrative only. No observed CEIS data.\n",
                                          encoding="utf-8")
    units, hours, targets = [], [], []
    rules = dict(capacity_bins=[], process_pairs=[], control_pairs=[])
    for n in range(1, 11):
        prod = f"Product{n:02}"
        s = "Example sector"
        rules["capacity_bins"].append(dict(sector=s, product=prod, capacity_unit="t/day",
                                            cuts=[500, 800, 1500, 2500], max_capacity=4000))
        rules["process_pairs"].append([s, prod, "A", "B"])
        for p in POLLUTANTS:
            rules["control_pairs"].append([s, prod, p, p+"_1", p+"_2"])
        # Targets 01-08 first reach five donors at their respective level.
        # 09 has two plants, 10 has none. The first plant has two units.
        ids = [0] + (list(range(1, 7)) if n <= 8 else [1, 2, 3] if n == 9 else [])
        for j in ids:
            uid = f"T{n:02}" if not j else f"D{n:02}_{j}"
            pid = f"site_{n:02}_{max(1, j-1)}" if j else "target_" + uid
            change = n if j >= 3 else 0
            prov, reg = ("B", "East") if change == 2 else ("C", "West") if change >= 3 else ("A", "East")
            proc = "B" if change in (6, 8) else "A"
            tech = "_2" if change in (7, 8) else "_1"
            units.append([uid, pid, "CEMS" if j else "non-CEMS", s, prod, proc, "furnace",
                          "1", "gas", "raw_A", prov, reg, 750 if change >= 4 else 500,
                          "t/day", "t", *[p + tech for p in POLLUTANTS]])
            if not j:
                targets.append([uid, "2023-06", 1200 + 10 * n])
                continue
            month = "05" if change >= 5 else "06"
            for k, p in enumerate(POLLUTANTS, 1):
                for h in range(4):
                    hours.append([uid, f"2023-{month}-15 {h:02}:00", p, k*(6+j+h), 900+20*j+70*h])
    write_csv(folder / "units.csv", UNIT_FIELDS, units)
    write_csv(folder / "hourly.csv", HOUR_FIELDS, hours)
    write_csv(folder / "activity.csv", TARGET_FIELDS, targets)
    (folder / "rules.json").write_text(json.dumps(rules, indent=2), encoding="utf-8")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true", help="Create synthetic inputs and run")
    mode.add_argument("--input", type=Path, help="Directory containing four input files")
    cli.add_argument("--out", type=Path, default=Path("results"), help="New or empty directory")
    cli.add_argument("--min-plants", type=int, default=5)
    cli.add_argument("--reps", type=int, default=10_000)
    cli.add_argument("--seed", type=int, default=2023)
    cli.add_argument("--weighting", choices=["pooled", "plant"], default="pooled")
    cli.add_argument("--pollutants", nargs="+", choices=POLLUTANTS, default=POLLUTANTS)
    cli.add_argument("--audit", action="store_true", help="Write private donor membership IDs")
    args = cli.parse_args()
    try:
        if args.demo:
            require(not args.out.exists() or not any(args.out.iterdir()), "Choose a new demo folder")
            args.input = args.out / "synthetic_inputs"
            make_demo(args.input)
            args.out = args.out / "synthetic_results"
            print("SYNTHETIC EXAMPLE ONLY")
        missing = run(args.input, args.out, args.min_plants, args.reps, args.seed,
                      args.weighting, args.pollutants, args.audit)
    except (ValueError, KeyError, OSError, TypeError, csv.Error) as e:
        cli.error(str(e))
    print(f"Outputs: {args.out.resolve()} | Unmatched unit-month-pollutants: {missing}")
    if missing:
        print("WARNING: Unmatched estimates are blank. Do not treat them as zero.")


if __name__ == "__main__":
    main()

