"""Choose visible views of STEP contours for paired profile error inspection."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import torch
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from src.inference import triangulate_faces
from src.parsing.step_parser import STEPParser
from src.instances.candidate_review import label
from scripts.review_plate_stages import raster_code


def error_cases(data,selection="all"):
    errors=[]
    for row in data:
        for ev in row["events"]:
            if ev["kind"]=="confusion":
                gt=row["ground_truth"][ev["gt_indices"][0]]
                prediction=row["predictions"][ev["pred_indices"][0]]
                if selection!="all" and (set(gt["face_ids"])==set(prediction["face_ids"]))!=(selection=="exact"):
                    continue
                errors.append(dict(name=row["part_id"],truth=gt,old=prediction))
    return errors


def diverse(cases):
    seen={}
    ordered=[]
    for k,item in enumerate(cases):
        pair=(item["truth"]["class_id"],item["old"]["class_id"])
        ordered.append((seen.get(pair,0),pair,k))
        seen[pair]=seen.get(pair,0)+1
    return [cases[i] for j,p,i in sorted(ordered,key=lambda r:(r[0],-seen[r[1]],r[2]))]


def views(step,gt,guess,w,h):
    raw=STEPParser(heal_topology=False).parse(step)
    faces=triangulate_faces(raw)
    vertices=np.array([v for f in faces for v in f["vertices"]])
    lo=vertices.min(0)
    hi=vertices.max(0)
    scale=max(hi-lo)
    center=(lo+hi)/2
    mesh=[]
    for face in faces:
        coords=(np.asarray(face["vertices"])-center)*260./scale
        mesh.append([coords.round(5).ravel().tolist(),np.ravel(face["triangles"]).tolist(),0])
    colors=[[4,144,133] if i in gt and i in guess else [230,135,31] if i in gt else
            [202,51,70] if i in guess else [193,207,215] for i in range(len(faces))]
    template=raster_code().replace("z=pos[n+2]-4.7625","z=pos[n+2]").replace(
        "const scale=zoom*Math.min(w*.953/(355.6*Math.abs(u)+241.3*Math.abs(v)),h*.945/((355.6*Math.abs(v)+241.3*Math.abs(u))*Math.abs(s)+9.525*Math.abs(c)));",
        "const scale=zoom*Math.min(w,h)/420;")
    script="const mesh="+json.dumps(mesh)+";"+template+"""
let faceColors="""+json.dumps(colors)+""",mask=new Set("""+json.dumps(sorted(set(gt+guess)))+""");
let best=-1,x=0,y=0;
for(let a=0;a<8;a++)for(let b of [-1.12,-.55,.55,1.12]){
  yaw=.33+a*Math.PI/4;pitch=b;
  raster(110,110,new Uint8ClampedArray(110*110*4));
  const counts=new Map;
  for(let i of ids)if(mask.has(i))counts.set(i,(counts.get(i)||0)+1);
  const score=[...counts.values()].reduce((s,n)=>s+Math.sqrt(n)+6,0);
  if(score>best){best=score;x=yaw;y=pitch}
}
yaw=x;pitch=y;
let width="""+str(w*2)+""",height="""+str(h*2)+""";
let pixels=new Uint8ClampedArray(width*height*4);
function fit(filter){
  zoom=1;panX=panY=0;raster(width,height,pixels);
  let minX=1e9,maxX=-1e9,minY=1e9,maxY=-1e9;
  for(const entry of entries){
    if(filter&&!mask.has(entry.i))continue;
    const a=entry.xyz;
    for(let i=0;i<a.length;i+=3){
      minX=Math.min(minX,a[i]);maxX=Math.max(maxX,a[i]);
      minY=Math.min(minY,a[i+1]);maxY=Math.max(maxY,a[i+1]);
    }
  }
  zoom=.88*Math.min(width/Math.max(1,maxX-minX),height/Math.max(1,maxY-minY));
  panX=(.5-(minX+maxX)/(2*width))*zoom;
  panY=(.5-(minY+maxY)/(2*height))*zoom;
  raster(width,height,pixels);
  process.stdout.write(Buffer.from(pixels.buffer));
}
fit(false);
faceColors=faceColors.map((c,i)=>mask.has(i)?c:null);
// The best view of a recess on the body can hide the ends of the
// isolated walls. Search again after removing the surrounding material.
best=-1;
for(let a=0;a<8;a++)for(let b of [-1.12,-.55,.55,1.12]){
  yaw=.33+a*Math.PI/4;pitch=b;
  zoom=1;panX=panY=0;raster(120,120,new Uint8ClampedArray(120*120*4));
  const counts=new Map;
  for(let i of ids)if(mask.has(i))counts.set(i,(counts.get(i)||0)+1);
  const score=[...counts.values()].reduce((s,n)=>s+Math.sqrt(n)+12,0);
  if(score>best){best=score;x=yaw;y=pitch}
}
yaw=x;pitch=y;fit(true);
"""
    buf=subprocess.run(["node"],input=script.encode(),stdout=subprocess.PIPE,check=True).stdout
    return [Image.frombytes("RGBA",(w*2,h*2),part).convert("RGB").resize((w,h),Image.Resampling.LANCZOS)
            for part in (buf[:w*h*16],buf[w*h*16:])]


def render(cases,steps,dest,title,corrected=False):
    if not cases:
        raise ValueError("No matching contours to render")
    w,h=227,166
    nc=3
    rows=(len(cases)+nc-1)//nc
    sx,sy=w*2+16,h+86
    page=Image.new("RGB",(sx*nc+16,sy*rows+94),"#eef3f6")
    d=ImageDraw.Draw(page)
    def text(x,y,value,size=15,bold=False,tint="#193445"):
        font=ImageFont.truetype("C:/Windows/Fonts/msyh"+("bd" if bold else "")+".ttc",size)
        d.text((x,y),value,font=font,fill=tint,anchor="lm")
    text(18,28,title,24,True)
    text(18,63,"左图显示原件位置，右图放大加工面集。蓝绿色为正确归属，橙色为缺面，红色为多占面。",16)
    for k,item in enumerate(cases):
        a,b=item["truth"],item["old"]
        x=16+(k%nc)*sx
        y=86+(k//nc)*sy
        d.rectangle((x,y,x+w*2,y+sy-14),fill="#fff")
        text(x+10,y+17,item["name"]+"   ·   "+str(len(a["face_ids"]))+" 面",14,False,"#567383")
        caption=("原判 "+label(b["class_id"])+"   →   改正为 "+label(a["class_id"]) if corrected
                 else "标注 "+label(a["class_id"])+"   /   预测 "+label(b["class_id"]))
        text(x+10,y+45,caption,17,True)
        pics=views(steps/(item["name"]+".step"),a["face_ids"],b["face_ids"],w,h)
        for i,pic in enumerate(pics):
            page.paste(pic,(x+i*w,y+60))
    dest.parent.mkdir(exist_ok=True,parents=True)
    page.save(dest)
    print(dest,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases",type=Path)
    p.add_argument("steps",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--title",default="通用模型 · 验证集轮廓复核")
    p.add_argument("--limit",type=int,default=12)
    p.add_argument("--offset",type=int,default=0)
    p.add_argument("--selection",default="all",choices=("all","exact","partial"))
    p.add_argument("--diverse",action="store_true")
    p.add_argument("--corrected",action="store_true")
    args=p.parse_args()
    cases=error_cases(json.loads(args.cases.read_text(encoding="utf-8-sig")),args.selection)
    if args.diverse:
        cases=diverse(cases)
    render(cases[args.offset:args.offset+args.limit],args.steps,args.dest,args.title,args.corrected)
