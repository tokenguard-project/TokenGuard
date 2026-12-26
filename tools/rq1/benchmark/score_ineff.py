# Score a labels file (labels.tsv / labels.v2.tsv) against a hits file.
# Same metric as ineffhits-1127/cmdr/score_min_h.py (copied 2026-11-28):
#   P = TP / selected; y=x counts in the P denominator but not TP;
#   a selected unit whose label type differs counts as FP of the hit type and
#   as FN of its own labelled type (the table rows are per type, so it shows up
#   as FPo in the hit-type row and missing from that type's TP).
# Usage: score_v2.py <labels.tsv> <hits.tsv> [--no-detail]
import csv, sys, collections

LAB, HITS = sys.argv[1], sys.argv[2]
SUB = ("A.2", "F.1", "F.2", "F.3", "F.4", "F.5", "F.6", "F.7")
lab = {}
for r in csv.DictReader(open(LAB, encoding='utf-8'), delimiter='\t'):
    lab[r['unit']] = r
hit = collections.defaultdict(set)
for r in csv.DictReader(open(HITS, encoding='utf-8'), delimiter='\t'):
    if r['unit'] in lab:
        hit[r['unit']].add(r['type'])
print('labels', len(lab), dict(collections.Counter(v['y'] for v in lab.values())),
      dict(collections.Counter(v.get('source', '') for v in lab.values())))
print('positives by type', dict(collections.Counter(v['type'] for v in lab.values() if v['y'] == '1')))
rows = [dict(harness=L['harness'], y=L['y'], type=L['type'], subs=hit.get(u, set())) for u, L in lab.items()]
print('labelled units:', len(rows), 'with a detector hit:', sum(1 for r in rows if r['subs']))
tot = collections.Counter()
print(f"{'type':5s} {'harness':12s} {'sel':>4s} {'TP':>4s} {'FP0':>4s} {'FPx':>4s} {'FPo':>4s} {'pos':>4s} {'P':>6s} {'R':>6s}")
for st in SUB:
    for h in ['ALL'] + sorted({r['harness'] for r in rows}):
        sub = [r for r in rows if h == 'ALL' or r['harness'] == h]
        sel = [r for r in sub if st in r['subs']]
        tp = sum(1 for r in sel if r['y'] == '1' and r['type'] == st)
        pos = sum(1 for r in sub if r['y'] == '1' and r['type'] == st)
        if not sel and not pos:
            continue
        f0 = sum(1 for r in sel if r['y'] == '0')
        fx = sum(1 for r in sel if r['y'] == 'x')
        fo = len(sel) - tp - f0 - fx
        P = round(tp / len(sel), 3) if sel else None
        R = round(tp / pos, 3) if pos else None
        print(f"{st:5s} {h:12s} {len(sel):4d} {tp:4d} {f0:4d} {fx:4d} {fo:4d} {pos:4d} {str(P):>6s} {str(R):>6s}")
        if h == 'ALL':
            tot['sel'] += len(sel); tot['tp'] += tp; tot['pos'] += pos
print(f"TOTAL sel={tot['sel']} TP={tot['tp']} pos={tot['pos']} "
      f"P={round(tot['tp']/tot['sel'],3) if tot['sel'] else None} "
      f"R={round(tot['tp']/tot['pos'],3) if tot['pos'] else None}")
