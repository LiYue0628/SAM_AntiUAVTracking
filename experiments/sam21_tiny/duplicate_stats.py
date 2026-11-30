"""Duplicate-track statistics from run_discovery diagnostics: ping-pong breaks, tracks per GT, duplicate births.

Usage: python duplicate_stats.py outputs/val_diag_pretrained outputs/val_diag_ft512
"""
import sys, json, csv, numpy as np
from collections import defaultdict, Counter
from pathlib import Path
sys.path.insert(0, "."); 
from run_baseline import read_mot
from analyze_id_breaks import xywh_iou
data=Path(r"D:\1A_liyue\code\CVPR_spilt_data_sampled_large\val")
for run in sys.argv[1:]:
    pred=Path(run)/"predictions"
    ev=list(csv.DictReader(open(Path(run)/"id_breaks/break_events.csv",encoding="utf-8-sig")))
    hist=defaultdict(list); pp=0
    for r in ev:
        k=(r["sequence"],r["gt_id"]); h=hist[k]
        if len(h)>=1 and h[-1][0]==r["new_id"]: pp+=1   # returns to the id held before A
        h.append((r["prev_id"],r["new_id"]))
    ntr=Counter(); births_after=0; births_dup=0; tot_birth=0
    for f in sorted(pred.glob("*.diag.jsonl")):
        labels=read_mot(data/"TrainLabels"/(f.name.split(".")[0]+".txt"))
        meta=json.loads((pred/(f.name.split(".")[0]+".json")).read_text())
        born={(fr,t) for fr,t in meta["births"]}
        for line in open(f):
            d=json.loads(line); gt=labels.get(d["frame"],[])
            for g in gt:
                n=sum(1 for t in d["tracks"] if t[2] and xywh_iou(t[2],g[1:])>=.3)
                ntr[min(n,3)]+=1
            # births this frame whose obs box overlaps a live track prediction (IoU>=.3): duplicate births
            if d["frame"]==1: continue
            for o in d["obs"]:
                if (d["frame"],o[0]) in born:
                    tot_birth+=1
                    if any(t[2] and xywh_iou(t[2],o[1:])>=.3 for t in d["tracks"]): births_dup+=1
    tot=sum(ntr.values())
    print(run, "breaks",len(ev),"ping-pong(new==id before A)",pp, round(pp/len(ev),3))
    print("  live tracks predicting each GT (IoU>=.3):",{k:round(v/tot,3) for k,v in sorted(ntr.items())})
    print("  births after frame1:",tot_birth,"of which overlapping a live track prediction:",births_dup, round(births_dup/max(1,tot_birth),3))
