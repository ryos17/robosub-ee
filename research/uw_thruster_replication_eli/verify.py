"""Check the public count table with Python 3.10+ and its standard library."""
import csv
from itertools import islice, product
from pathlib import Path

FIELDS = "system level ch idx errors n_ref subs dels ins".split()
IDS = range(35, 58)
SYSTEMS = ("S0", "S1", "S2", "S3")
LEVELS = {"L1": ("L1",), "L2": ("L2",), "All": ("L1", "L2")}
PAIRS = ((1, 0), (2, 0), (3, 0), (2, 1), (3, 2), (3, 1))


def read_counts():
    expected = set(product(SYSTEMS, LEVELS["All"], range(4), IDS))
    expected.update(product(["clean"], ["clean"], range(4), IDS))
    errors, words = {}, {}
    with Path(__file__).with_name("evidence.csv").open(newline="") as f:
        rows = csv.reader(f)
        if next(rows) != FIELDS:
            raise ValueError("Unexpected columns")
        for system, level, *values in rows:
            ch, idx, err, n, sub, delete, insert = map(int, values)
            key = system, level, ch, idx
            if key not in expected:
                raise ValueError(f"Duplicate or unexpected key {key}")
            expected.remove(key)
            if min(sub, delete, insert) < 0 or err != sub + delete + insert:
                raise ValueError(f"Invalid edits {key}")
            if n <= 0 or sub + delete > n or words.setdefault(idx, n) != n:
                raise ValueError(f"Invalid or mismatched reference length {key}")
            errors[key] = err
    if expected:
        raise ValueError(f"Missing {len(expected)} keys")
    print(f"Validated {len(errors)} items across {len(words)} sentences")
    return errors, words


def draws():
    """PCG64 starting at NumPy default_rng(0), bounded to 23 via multiply-high."""
    state = 35399562948360463058890781895381311971
    mask = (1 << 64) - 1
    while True:
        state = (state * 47026247687942121848144207491837523525
                 + 87136372517582989555478159403783844777) % (1 << 128)
        x = (state >> 64) ^ (state & mask)
        r = state >> 122
        value = ((x >> r) | (x << (64 - r))) & mask
        for half in (value & 0xffffffff, value >> 32):
            scaled = half * len(IDS)
            if (scaled & 0xffffffff) >= (1 << 32) % len(IDS):
                yield scaled >> 32


def interval(samples):
    ordered = sorted(samples)

    def percentile(q):
        pos = q * (len(samples) - 1)
        i = int(pos)
        return ordered[i] + (pos - i) * (ordered[i + 1] - ordered[i])

    return f"[{percentile(.025):.1f}, {percentile(.975):.1f}]"


def main():
    errors, words = read_counts()
    stream = draws()
    samples = [tuple(islice(stream, len(IDS))) for _ in range(10000)]
    contrasts = {}
    for label, levels in {"clean": ("clean",), **LEVELS}.items():
        systems = ("clean",) if label == "clean" else SYSTEMS
        columns = [[4 * len(levels) * words[i] for i in IDS]]
        for s in systems:
            columns.append([sum(errors[s, l, c, i] for l in levels for c in range(4))
                            for i in IDS])
        n, *totals = map(sum, columns)
        reps = [[sum(col[i] for i in draw) for draw in samples] for col in columns]
        for j, (s, e) in enumerate(zip(systems, totals)):
            ci = interval([100 * a / b for a, b in zip(reps[j+1], reps[0])])
            reduction = 100 * (totals[0] - e) / totals[0]
            print(label, s, f"{e}/{n} = {100*e/n:.3f}% {ci}",
                  f"reduction vs S0 {totals[0]-e} errors, {100*(totals[0]-e)/n:.3f} pp,"
                  f" {reduction:.3f}%" if j else "")
        if label == "clean":
            continue
        for a, b in PAIRS:
            diffs = [100 * (x / d - y / d)
                     for x, y, d in zip(reps[a+1], reps[b+1], reps[0])]
            tail = min(sum(x <= 0 for x in diffs), sum(x >= 0 for x in diffs))
            contrasts[a, b, label] = (2 * tail / len(samples),
                                       100 * (totals[a] - totals[b]) / n, interval(diffs))
        print(label, "omitted sentence, remaining words, errors in S0 S1 S2 S3 order")
        for i, row in zip(IDS, zip(*columns)):
            print(i, n - row[0], *(t - e for t, e in zip(totals, row[1:])))
    for baseline in (True, False):
        family = [k for k in contrasts if (k[1] == 0) == baseline]
        adjusted = 0
        for rank, key in enumerate(sorted(family, key=contrasts.get)):
            p, delta, ci = contrasts[key]
            adjusted = min(1, max(adjusted, (len(family) - rank) * p))
            a, b, label = key
            print(f"S{a}-S{b} {label} {delta:.3f} {ci} Holm p {adjusted:.4f}")


if __name__ == "__main__":
    main()
