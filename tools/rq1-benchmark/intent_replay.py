#!/usr/bin/env python3
"""Local intent-replay utilities: frozen index extraction, request pool ledger,
seed-1114 label-0 sampling and answer/cache status accounting.

The module never prints request or trace text.  It handles only paths, counts,
uids and hashes; request bodies stay inside the generated request rows.
"""
from __future__ import annotations

import argparse, collections, csv, gzip, hashlib, json, random, shutil, zipfile
from pathlib import Path

SEED=1114
CAP=400


def fingerprint_json(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()


def family_of(checks):
    parts=[]
    if "ASK" in checks: parts.append("ASK")
    if "E3" in checks: parts.append("E3")
    if any(str(c).startswith("L") for c in checks): parts.append("L")
    if any(str(c).startswith("Q") for c in checks): parts.append("Q")
    return "+".join(parts) or "none"


def allocate(sizes,n,minimum=30):
    total=sum(sizes.values())
    if not total or n<=0: return {f:0 for f in sizes},False
    small=[f for f,s in sizes.items() if n*s/total<minimum]
    big=[f for f in sizes if f not in small]
    quotas={f:min(minimum,sizes[f]) for f in small}
    budget=n-sum(quotas.values())
    infeasible=budget<0
    if infeasible:
        quotas={}
        for m in range(minimum-1,0,-1):
            trial={f:min(sizes[f],max(m,int(n*sizes[f]/total))) for f in sizes}
            if sum(trial.values())<=n:
                quotas=trial; break
        if not quotas: quotas={f:min(sizes[f],max(1,int(n*sizes[f]/total))) for f in sizes}
        left=n-sum(quotas.values())
        fracs={f:n*sizes[f]/total-int(n*sizes[f]/total) for f in sizes}
        for f in sorted(sizes,key=lambda x:-fracs[x]):
            while left>0 and quotas[f]<sizes[f]: quotas[f]+=1; left-=1
    elif budget>0 and big:
        big_total=sum(sizes[f] for f in big); fracs={}
        for f in big:
            ideal=budget*sizes[f]/big_total
            quotas[f]=min(sizes[f],int(ideal)); fracs[f]=ideal-int(ideal)
        left=n-sum(quotas.values())
        for f in sorted(big,key=lambda x:-fracs[x]):
            if left<=0: break
            if quotas[f]<sizes[f]: quotas[f]+=1; left-=1
    elif budget>0:
        for f in sorted(sizes,key=lambda x:-sizes[x]):
            add=min(sizes[f]-quotas.get(f,0),budget)
            quotas[f]=quotas.get(f,0)+add; budget-=add
            if budget<=0: break
    return {f:min(quotas.get(f,0),sizes[f]) for f in sizes},infeasible


def classify_answer(row):
    if row and row.get("error") in {"cache_miss","provider_unavailable"}: return "missing_answer"
    if row is None or row.get("verdict") is None:
        if row and row.get("error") in {"invalid_response","empty_response","parse_error"}: return "bad_response"
        return "missing_answer"
    if row.get("error") in {"invalid_response","empty_response","parse_error"}: return "bad_response"
    verdict=row.get("verdict")
    if verdict=="CANNOT_DECIDE": return "cannot_decide"
    if verdict=="REDUNDANT": return "answered_violation_only" if row.get("kind")=="intent_violation:v1" else "answered_hit"
    return "answered_miss"


def read_tsv(path):
    with open(path,encoding="utf-8-sig",newline="") as f: return list(csv.DictReader(f,delimiter="\t"))


def write_tsv(path,rows,fields):
    path.parent.mkdir(parents=True,exist_ok=True)
    with open(path,"w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fields,delimiter="\t",lineterminator="\n",extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def iter_request_rows(dirs):
    for d in dirs:
        for path in sorted(Path(d).glob("**/*.jsonl*")):
            try:
                if path.suffix==".gz": stream=gzip.open(path,"rt",encoding="utf-8")
                else: stream=path.open(encoding="utf-8")
                with stream:
                    for line in stream:
                        if line.strip():
                            row=json.loads(line); row["_source"]=path.parent.name+"/"+path.name; yield row
            except (OSError,EOFError,json.JSONDecodeError): continue


def extract_index(zip01,traces_file,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    wanted=set(Path(traces_file).read_text(encoding="utf-8-sig").split())
    z=zipfile.ZipFile(zip01); merged={}
    for name in ['ppt','domestic','pilot','b1','b2','pi2','topup','o3-opencode','o3-antigravity','o3-pi']:
        try: idx=json.loads(z.read('indexes/'+name+'.json').decode())['index']
        except KeyError: continue
        for t,e in idx.items(): merged.setdefault(t,e)
    found={}
    for t in sorted(wanted):
        if t not in merged: continue
        e=dict(merged[t]); rec=str(Path(e['events_path']).parent).replace(chr(92),'/')
        ok=True
        for suffix in ['events.jsonl','call_map.jsonl','trace_index.jsonl']:
            member=rec+'/'+suffix; target=out/member; target.parent.mkdir(parents=True,exist_ok=True)
            try:
                if not target.exists():
                    with z.open(member) as src, target.open('wb') as dst: shutil.copyfileobj(src,dst,1<<20)
            except KeyError: ok=False
        if not ok: continue
        e['events_path']=str((out/e['events_path']).resolve())
        found[t]=e
    missing=sorted(wanted-set(found))
    (out/'freeze-index.json').write_text(json.dumps({'index':found},ensure_ascii=False),encoding='utf-8')
    summary={'wanted':len(wanted),'found':len(found),'missing':len(missing),'missing_ids':missing,'zip_sha256':sha256_file(zip01)}
    (out/'freeze-extract-manifest.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))


def sha256_file(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()


def compile_send_list(labels_path,request_dirs,out_dir,ad_run_dirs=()):
    labels=read_tsv(labels_path)
    pool={}
    for row in iter_request_rows(request_dirs): pool.setdefault(row.get('unit'),row)
    pool.pop(None,None)
    hits=set(); completed=set()
    for d in ad_run_dirs:
        for path in Path(d).glob('*.json'):
            if path.name=='run-manifest.json': continue
            try: j=json.loads(path.read_text(encoding='utf-8'))
            except Exception: continue
            completed.add(j.get('trace',''))
            old=j.get('old') or {}
            if isinstance(old,dict): hits.update(old.keys())
            elif isinstance(old,list): hits.update(str(x) for x in old)
    intent_rows=[r for r in labels if r.get('family')=='intent']
    by_unit={r['unit']:r for r in labels}
    epos=[r for r in intent_rows if r.get('y')=='1' and r.get('type','').startswith('E')]
    # Label-0 negatives are not restricted to family=intent: the v2 release
    # carries E positives in family=intent and their label-0 pool peers in the
    # other families.  The frame is every y=0 label with a built request and
    # no structural hit, exactly as the 11-28 sampling protocol defines it.
    frame=[r for r in labels if r.get('y')=='0' and r.get('unit') in pool and r['unit'] not in hits]
    sizes=collections.Counter(pool[r['unit']].get('family') or family_of(pool[r['unit']].get('checks',[])) for r in frame)
    n=min(CAP,len(frame)); quotas,infeasible=allocate(dict(sizes),n,30)
    byfam=collections.defaultdict(list)
    for r in frame: byfam[pool[r['unit']].get('family') or family_of(pool[r['unit']].get('checks',[]))].append(r['unit'])
    rng=random.Random(SEED); sample=[]
    for fam in sorted(byfam):
        units=sorted(byfam[fam]); rng.shuffle(units); sample += units[:min(quotas.get(fam,0),len(units))]
    chosen={r['unit']:'epos' for r in epos if r['unit'] in pool}
    for u in sample: chosen.setdefault(u,'label0')
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    with (out/'send-list.jsonl').open('w',encoding='utf-8') as f:
        for u in sorted(chosen):
            row=dict(pool[u]); lab=by_unit.get(u,{})
            row.update({'cohort':chosen[u],'label_y':lab.get('y',''),'label_type':lab.get('type',''),'trace':lab.get('trace_id') or row.get('trace',''),'part':lab.get('part',''),'batch':lab.get('batch',''),'harness':lab.get('harness','')})
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
    coverage=[]
    for r in intent_rows:
        u=r['unit']
        coverage.append({'uid':r.get('uid',''),'unit':u,'trace_id':r.get('trace_id',''),'part':r.get('part',''),'y':r.get('y',''),'type':r.get('type',''),'request_found':'1' if u in pool else '0','send':'1' if u in chosen else '0','structural_hit':'1' if u in hits else '0','reason':'' if u in pool else 'not_built_or_no_case'})
    write_tsv(out/'request-coverage.tsv',coverage,['uid','unit','trace_id','part','y','type','request_found','send','structural_hit','reason'])
    stats={'pool_units':len(pool),'intent_rows':len(intent_rows),'epos_total':len(epos),'epos_in_pool':sum(1 for r in epos if r['unit'] in pool),'epos_missing':sum(1 for r in epos if r['unit'] not in pool),'label0_frame':len(frame),'sample_drawn':len(sample),'sample_cap':CAP,'sample_seed':SEED,'min30_infeasible':infeasible,'family_frame':dict(sorted(sizes.items())),'family_quotas':quotas,'send_units':len(chosen),'send_by_cohort':dict(collections.Counter(chosen.values())),'send_by_part':dict(collections.Counter((by_unit.get(u) or {}).get('part','') for u in chosen))}
    (out/'sample-stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(stats,ensure_ascii=False))


def audit_answers(send_list,results_path,out_dir):
    send=[json.loads(x) for x in Path(send_list).read_text(encoding='utf-8').splitlines() if x.strip()]
    results={}
    rp=Path(results_path)
    if rp.exists():
        for line in rp.read_text(encoding='utf-8').splitlines():
            if line.strip():
                row=json.loads(line); results[row.get('unit')]=row
    rows=[]
    for s in send:
        u=s.get('unit'); res=results.get(u); status=classify_answer(res)
        rows.append({'unit':u,'trace_id':s.get('trace',''),'cohort':s.get('cohort',''),'part':s.get('part',''),'request_sha256':fingerprint_json(s.get('request')),'status':status,'error':(res or {}).get('error','') or '','kind':(res or {}).get('kind','') or '','cache_action':'reuse' if status in {'answered_hit','answered_miss','answered_violation_only','cannot_decide'} else 'needs_local_retry'})
    counts=dict(collections.Counter(r['status'] for r in rows))
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    write_tsv(out/'answer-ledger.tsv',rows,['unit','trace_id','cohort','part','request_sha256','status','error','kind','cache_action'])
    retry=[r['unit'] for r in rows if r['cache_action']=='needs_local_retry']
    (out/'retry-units.txt').write_text('\n'.join(retry)+('\n' if retry else ''),encoding='utf-8')
    summary={'send_rows':len(send),'result_rows':len(results),'status_counts':counts,'needs_local_retry':len(retry)}
    (out/'answer-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False))


def main():
    ap=argparse.ArgumentParser(); sub=ap.add_subparsers(dest='cmd',required=True)
    p=sub.add_parser('extract-index'); p.add_argument('--zip01',required=True); p.add_argument('--traces',required=True); p.add_argument('--out',required=True)
    p=sub.add_parser('compile-send-list'); p.add_argument('--labels',required=True); p.add_argument('--requests',nargs='+',required=True); p.add_argument('--ad-runs',nargs='*',default=[]); p.add_argument('--out',required=True)
    p=sub.add_parser('audit-answers'); p.add_argument('--send-list',required=True); p.add_argument('--results',required=True); p.add_argument('--out',required=True)
    a=ap.parse_args()
    if a.cmd=='extract-index': extract_index(a.zip01,a.traces,a.out)
    elif a.cmd=='compile-send-list': compile_send_list(a.labels,a.requests,a.out,a.ad_runs)
    elif a.cmd=='audit-answers': audit_answers(a.send_list,a.results,a.out)

if __name__=='__main__': main()
