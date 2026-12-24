"""Visual and numeric audit for VP-01. Only this evaluator reads its reference labels."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from PIL import Image, ImageDraw, ImageFont
from src.instances.metrics import evaluate_instances

SAMPLE=ROOT/"data/VP-01"
DEFAULT_OUT=ROOT/"outputs/vp01_20261223"

REFERENCE={
    "slot":"圆环槽 圆端盲槽 圆角矩形环槽 六边形环槽 L形环槽 长圆环槽 C形环槽 圆弧通槽 横向圆端盲槽 矩形开口盲槽",
    "pocket":"留岛背腔 圆形浅腔 圆角矩形盲腔 六边形盲腔 三角盲腔 腰形圆端腔",
    "hole":"柱形沉头通孔 直通孔 带止口矩形通窗 长圆通孔 腔底盲孔 阶梯长圆通孔 平底盲孔 阶梯盲孔 六边形通孔 圆角矩形通孔"
}
FAMILY={name:family for family,names in REFERENCE.items() for name in names.split()}
NET_FAMILY={k:group for group,ids in {"hole":[1,2,3,4,12],"slot":[5,6,7,11,17,18,19],
             "pocket":[13,14,15,16],"step":[8,9,10,20,21,22],"other":[0,23]}.items() for k in ids}
GROUPS=["hole","slot","pocket","step","other"]
NAMES={"hole":"孔与闭合通窗","slot":"槽","pocket":"型腔","step":"台阶","other":"倒角 / 圆角","empty":"未分配",
       "exact":"面集与大类一致","label":"面集正确 · 大类错","partial":"面集有出入",
       "miss":"未覆盖面","stock":"毛坯误占","base":"板坯","subtype":"大类正确 · 细类错"}
COLORS={"base":"#becbd2","hole":"#5945ae","slot":"#057d9c","pocket":"#ce752b","step":"#968139",
        "other":"#a32654","empty":"#becbd2","exact":"#06806d","label":"#7859c8",
        "partial":"#eb9127","miss":"#d74341","stock":"#501d44","picked":"#1672c9","subtype":"#346aca"}

def read(path):
    return path.read_text(encoding="utf-8-sig")

def load(path):
    return json.loads(read(path))

def write(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")

def reference():
    doc=load(SAMPLE/"features.json")
    if hashlib.sha256((SAMPLE/doc["step"]).read_bytes()).hexdigest()!=doc["sha256"]:
        raise ValueError("Reference STEP hash mismatch")
    owners=[-1]*doc["face_count"]
    for k,item in enumerate(doc["features"]):
        if item["feature_id"]!=k:
            raise ValueError("Feature IDs must be dense")
        for f in item["face_ids"]:
            if owners[f]!=-1:
                raise ValueError("Overlapping reference faces")
            owners[f]=k
        item["family"]=FAMILY[item["kind"].replace(" ","")] if k else "base"
    if owners!=doc["face_to_operation"] or min(owners)<0:
        raise ValueError("Unassigned or reordered reference")
    return doc

def mesh(doc):
    html=read(SAMPLE/"index.html")
    raw=html.split("const data=",1)[1]
    ref=json.loads(raw.split(",mesh=",1)[0])
    payload=raw.split(",mesh=",1)[1].split(";\nconst colors=",1)[0]
    faces=json.loads(payload)
    if ref["sha256"]!=doc["sha256"] or [a[2] for a in faces]!=doc["face_to_operation"]:
        raise ValueError("Mesh not matched to canonical STEP faces")
    return faces

def predictions(doc,data):
    if data["part_sha256"]!=doc["sha256"] or data["num_faces"]!=doc["face_count"]:
        raise ValueError("Result uses a different STEP")
    rows=[]
    for i,item in enumerate(data["instances"]):
        label=item.get("plate_label")
        rows.append(dict(id=i,face_ids=sorted(item["face_ids"]),family=item.get("family") or NET_FAMILY[item["class_id"]],
                         name=label or item["class_cn"], local_label=label,score=item.get("score"),
                         evidence=item.get("plate_evidence",item.get("candidate_revision"))))
    return rows

def compare(doc,rows):
    n=doc["face_count"]
    gt=doc["features"][1:]
    def measure(typed):
        def as_mask(item):
            return dict(class_id=GROUPS.index(item["family"]) if typed else 0,face_ids=item["face_ids"])
        return evaluate_instances(list(map(as_mask,rows)),list(map(as_mask,gt)),n,
                                  thresholds=(.5,1.),include_per_class=False)["thresholds"]
    masks=measure(False)
    typed=measure(True)
    assignment=[-1]*n
    for p,item in enumerate(rows):
        if not item["face_ids"]:
            raise ValueError(f"Empty prediction {p}")
        for f in item["face_ids"]:
            if not isinstance(f,int) or f<0 or f>=n or assignment[f]!=-1:
                raise ValueError(f"Invalid or overlapping predicted face {f}")
            assignment[f]=p
    owners=doc["face_to_operation"]
    fields=["exact","label","partial","miss"]
    totals=Counter()
    status=["stock" if p>=0 else "base" for p in assignment]
    operations=[]
    for item in gt:
        faces=set(item["face_ids"])
        overlaps=Counter(assignment[f] for f in faces if assignment[f]>=0)
        def iou(p):
            return overlaps[p]/(len(rows[p]["face_ids"])+len(faces)-overlaps[p])
        candidates=sorted(overlaps,key=lambda p:(-iou(p),p))
        best=candidates[0] if candidates else None
        match=rows[best] if best is not None else None
        same=match and set(match["face_ids"])==faces
        family=bool(match and match["family"]==item["family"])
        fine=bool(same and match["local_label"]==item["kind"])
        state=("exact" if family else "label") if same else "partial" if match else "miss"
        totals[state]+=1
        totals["fine"]+=int(fine)
        totals["split"]+=len(candidates)>1
        for f in faces:
            status[f]=state if assignment[f]>=0 else "miss"
        operations.append(dict(id=item["feature_id"],zone=item["parameters"]["zone"],kind=item["kind"],
                    family=item["family"],state=state,overlap=candidates,best=best,iou=iou(best) if match else 0.,
                    missing=sorted(faces-set(match["face_ids"])) if match else sorted(faces),
                    extra=sorted(set(match["face_ids"])-faces) if match else [],fine=fine))
    groups={}
    for family in REFERENCE:
        group=[op for op in operations if op["family"]==family]
        groups[family]=dict(truth=len(group),**{s:sum(r["state"]==s for r in group) for s in fields})
    for item in rows:
        item["overlap"]=sorted({owners[f] for f in item["face_ids"]} - {0})
        totals["merge"]+=len(item["overlap"])>1
    totals["claimed"]=sum(p>=0 for p in assignment)
    totals["stock"]=status.count("stock")
    totals["right_family_faces"]=sum(p>=0 and rows[p]["family"]==doc["features"][owners[f]]["family"]
                                     for f,p in enumerate(assignment))
    totals["uncovered_faces"]=status.count("miss")
    assert totals["exact"]+totals["label"]==masks["1.0"]["tp"]
    assert totals["exact"]==typed["1.0"]["tp"]
    return dict(count=len(rows),truth=len(gt),native_labels=bool(rows) and all(r["local_label"] for r in rows),
                **{s:totals[s] for s in fields},
                **{s:totals[s] for s in ("claimed","stock","right_family_faces","uncovered_faces","split","merge","fine")},
                groups=groups,mask_f1=masks["1.0"]["f1"],family_f1=typed["1.0"]["f1"],
                mask_50=masks["0.5"]["tp"],family_50=typed["0.5"]["tp"]),operations,status,assignment

def evaluate(directory,tag,title,data):
    doc=reference()
    rows=predictions(doc,data)
    result,ops,status,assignment=compare(doc,rows)
    family=[rows[p]["family"] if p>=0 else "empty" for p in assignment]
    folder=directory/tag
    folder.mkdir(exist_ok=True,parents=True)
    pack=dict(title=title,tag=tag,sha256=doc["sha256"],summary=result,operations=ops,rows=rows,
              status=status,assignment=assignment,family=family)
    write(folder/"audit.json",pack)
    with (folder/"operations.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow("操作ID 工位 CAD名称 大类 面集复核 预测编号 候选名称 交并比 缺面 多占面 关联预测编号 细类同名且面集一致".split())
        for op in ops:
            i=op["best"]
            writer.writerow([op["id"],op["zone"],op["kind"],NAMES[op["family"]],NAMES[op["state"]],
                             i,rows[i]["name"] if i is not None else "",round(op["iou"],6),
                             *(" ".join(map(str,op[k])) for k in ("missing","extra","overlap")),op["fine"]])
    print(title,json.dumps(result,ensure_ascii=False),flush=True)
    return pack


def raster_code():
    # Reuse the project's z-buffer and lighting so stage comparisons share the same camera.
    text=read(ROOT/"scripts/vacuum_plate_viewer.html").split("const entries=",1)[1].split("// BROWSER",1)[0]
    text="const entries="+text
    start=text.index("  const f=fs[owner]")
    end=text.index("  for(let n=0;n<pos",start)
    return text[:start]+"""  const col=faceColors[i];
  if(!col)continue;
"""+text[end:]

def render(doc,pack,folder,*,face_mesh=None):
    w,h=820,494
    status=pack["status"].copy()
    if pack["summary"]["native_labels"]:
        for op in pack["operations"]:
            if op["state"]=="exact" and not op["fine"]:
                for f in doc["features"][op["id"]]["face_ids"]:
                    status[f]="subtype"
    palettes=[[list(bytes.fromhex(COLORS[k][1:])) for k in row] for row in (pack["family"],status)]
    geometry=mesh(doc) if face_mesh is None else face_mesh
    if len(geometry)!=doc["face_count"] or [f[2] for f in geometry]!=doc["face_to_operation"]:
        raise ValueError("The audit mesh does not match the STEP face order")
    script="const mesh="+json.dumps(geometry,separators=(",",":"))+";"+raster_code()+"""
let faceColors;
yaw=.11;
for(faceColors of """+json.dumps(palettes)+"""){
  for(pitch of [1.035,-1.035]){
    const raw=new Uint8ClampedArray("""+str(4*w*h*4)+""");
    raster("""+str(w*2)+","+str(h*2)+""",raw);
    process.stdout.write(Buffer.from(raw.buffer));
  }
}
"""
    raw=subprocess.run(["node"],input=script.encode("utf-8"),stdout=subprocess.PIPE,check=True).stdout
    paper=Image.new("RGB",(w*2+96,2*h+295),"#f3f6f8")
    draw=ImageDraw.Draw(paper)
    def text(x,y,label,size,bold=False,tint="#193344"):
        font=ImageFont.truetype("C:/Windows/Fonts/msyh"+("bd" if bold else "")+".ttc",size)
        draw.text((x,y),label,font=font,fill=tint,anchor="lm")
    stat=pack["summary"]
    text(32,42,"VP-01    /    "+pack["title"],32,True)
    detail=f"      面集与细类一致 {stat['fine']} / {stat['truth']}" if stat["native_labels"] else ""
    text(32,92, f"输出 {stat['count']} 个实例      面集完整 {stat['exact']+stat['label']} / {stat['truth']}      面集与大类一致 {stat['exact']} / {stat['truth']}"+detail+f"      完全漏检 {stat['miss']}      毛坯误占 {stat['stock']} 面",22)
    stride=w*h*16
    assert len(raw)==stride*4
    for i in range(4):
        x=32+(i%2)*(w+32)
        y=168+(i//2)*(h+70)
        caption=("识别大类" if i<2 else "对照 CAD 操作面集")+("    ·    背面" if i%2 else "    ·    正面")
        text(x,y-26,caption,20,True)
        view=Image.frombytes("RGBA",(w*2,h*2),raw[i*stride:(i+1)*stride]).convert("RGB")
        paper.paste(view.resize((w,h),Image.Resampling.LANCZOS),(x,y))
    diff_keys=["exact","label","partial","miss","stock"]+(["subtype"] if stat["native_labels"] else [])
    for j,keys in enumerate((["hole","slot","pocket","step","other","empty"],diff_keys)):
        x=32
        y=2*h+242+j*34
        for key in keys:
            draw.rounded_rectangle((x,y-8,x+16,y+8),3,fill=COLORS[key])
            text(x+24,y,"面集与细类一致" if key=="exact" and stat["native_labels"] else NAMES[key],17)
            x+=max(128,len(NAMES[key])*18+65)
    paper.save(folder/"comparison.png")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=DEFAULT_OUT)
    parser.add_argument("--result",type=Path)
    parser.add_argument("--tag")
    parser.add_argument("--title")
    opt=parser.parse_args()
    doc=reference()
    stages=[("01_unified","原 18k","unified"),("02_step","阶梯增强","step"),
            ("03_candidates","综合候选","candidates")]
    if opt.result:
        if not opt.tag or not opt.title:
            parser.error("--result needs --tag and --title")
        stages=[(opt.tag,opt.title,None)]
    for tag,title,mode in stages:
        source=opt.result or opt.out/"baseline"/(mode+".json")
        pack=evaluate(opt.out,tag,title,load(source))
        render(doc,pack,opt.out/tag)

if __name__=="__main__":
    main()
