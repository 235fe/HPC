"""Recompute the manuscript's matched comparisons from the archived rows."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean
from decimal import Decimal, ROUND_HALF_UP

ROOT = Path(__file__).resolve().parent / 'results'


def rows(name):
    with (ROOT / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def check(condition, label):
    if not condition:
        raise ValueError(label)


def summary(label, data, n, hits, calls=None):
    check(len(data) == n, label)
    fields = []
    if hits is not None:
        check(sum(x[0] for x in data.values()) == hits, label)
        rate = (Decimal(hits*100)/n).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
        fields.append(f'{hits}/{n} ({rate}%)')
    if calls is not None:
        check(sum(x[1] for x in data.values()) == calls, label + ' calls')
        fields.append(f'{calls:,} calls')
    print(label + ': ' + ', '.join(fields))


def main():
    by_method = defaultdict(dict)
    for r in rows('libero.csv'):
        panel = r['panel'], r['method']
        key = tuple(r[x] for x in ('suite', 'task', 'state_rank', 'policy_seed'))
        check(key not in by_method[panel], 'duplicate')
        by_method[panel][key] = tuple(int(r[k]) if r[k] else None for k in ('success', 'idm_calls'))
    for panel, size, entries in [
        ('IX-A', 1280, [('Direct',793,0), ('HPC-State',849,3425),
                        ('HPC-Rand',886,3580), ('Random proposals',849,3710),
                        ('Periodic proposals',859,3700)]),
        ('V-clean', 320, [('Direct',314,None), ('HPC-State',315,None)]),
        ('IX-B', 320, [('State-score-only',195,510), ('HPC-Anchor',225,744)]),
        ('IX-D', 160, [('HPC-State',None,431), ('HPC-Rand',None,454),
                       ('Random proposals',None,480), ('Periodic proposals',None,472)])]:
        keys = by_method[panel, entries[0][0]].keys()
        for name, hits, calls in entries:
            data = by_method[panel, name]
            check(data.keys() == keys, 'pairing ' + panel)
            summary(panel + ' ' + name, data, size, hits, calls)
    subset = by_method['IX-B', 'HPC-Anchor']
    for name, hits, calls in [('Direct',195,0), ('HPC-State',203,871), ('HPC-Rand',217,903)]:
        matched = {key: by_method['IX-A', name][key] for key in subset}
        summary('IX-B ' + name, matched, 320, hits, calls)
    times = defaultdict(dict)
    for r in rows('gaussian_timing.csv'):
        t = times[r['method']]
        check(r['episode'] not in t, 'duplicate timing record')
        t[r['episode']] = float(r['policy_seconds'])
    for name, target in [('Direct',13.07), ('HPC-State',13.59), ('Always-IDM',30.50)]:
        t = times[name]
        check(len(t) == 160 and t.keys() == times['Direct'].keys(), 'timing pairs')
        check(round(mean(t.values()),2) == target, name)
        print(f'II-B {name}: {mean(t.values()):.2f} s')
    reduction = 1 - mean(times['HPC-State'].values())/mean(times['Always-IDM'].values())
    print(f'II-B mean policy time reduction: {100*reduction:.1f}%')
    plus = rows('libero_plus.csv')
    check(len(plus) == 10030, 'Plus count')
    for prefix, name, hits, calls in [('state','HPC-State',6680,28797),
                                     ('anchor','HPC-Anchor',6747,24380)]:
        data = {r['instance_id']: (int(r[prefix+'_success']),int(r[prefix+'_calls']))
                for r in plus}
        summary('IV ' + name, data, 10030, hits, calls)


if __name__ == '__main__':
    main()
