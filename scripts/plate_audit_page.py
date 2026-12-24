"""Publish the self-contained VP-01 comparison from audited STEP predictions."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from scripts.review_plate_stages import (DEFAULT_OUT, COLORS, NAMES, reference, mesh, raster_code, load,
                                         evaluate, render, read, write)


STAGES=[
    ("01_unified","原 18k","正面大片支路混进型腔，背面有四处留岛腔完全空白。",
     "检查阶梯增强能否拆开跨工位实例，同时核对可用查询数量。",13),
    ("02_step","阶梯增强","与原 18k 的面集和大类一致，网格交点仍无法独立选取。",
     "检查原综合候选是否能绕开固定查询数量，补回独立支路。",19),
    ("03_candidates","综合候选","24 个输出中有 23 个跨越多道操作。单实体只有 64 个查询位置，容不下 146 道操作。",
     "按板厚方向提取独立底面与侧壁片段，保留原轮廓网络作为对照。",68),
    ("04_depth","按深度分面","背面六个腔都已完整。网格支路在交点处分段，阶梯孔的上下层也被拆开。",
     "用神经网络判断跨槽续接和同心层级，核对底面及两侧壁。",19),
    ("05_links","网络续接","网格和阶梯长圆孔接好。圆形浅腔两边的同宽支路却被接成一条，止口窗仍分两层。",
     "增加等宽对向槽、背腔出口和内外圆角不同心的台肩训练样本。",28),
    ("06_context","对向支路","右上各支路已独立，左下止口窗也完整。大量完整环槽仍被判成腔。",
     "固定面集，对比冻结轮廓网络与融合局部证据的 26 类复判网络。",27),
    ("07_review","局部复判","正面长圆环槽与背面型腔错并，两条长槽错拆。L 形和 C 形环槽仍被判成圆角矩形环槽。",
     "测量缺口与两侧开口朝向，补充背面开腔和等距偏置的环槽训练样本。",56),
    ("08_bridge","缺口与轮廓","中下工位正反面分开，右下长槽连续，L 形与 C 形的细类已区分。",
     "从原始 STEP 冷启动，检查正反面、独立留出试件和变换后重新导出的副本。",73),
    ("09_inference","双端复核","板件模式从 STEP 读出 214 个片段，网络判为 146 个实例。逐面核对两端的类别和归属。",
     "对照 CAD 面集，切换上一阶段、查看九面阶梯长圆孔和遮挡的腔底孔。VP-01 是开发参考件。",85),
]


def encode(data):
    return json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")


def build(out,render_all=False,*,extra=None):
    doc=reference()
    stages=[]
    summary=[]
    dest=out if extra is None else extra[2]
    definitions=list(STAGES)
    if extra:
        report,release,_=extra
        if report["sha256"]!=doc["sha256"]:
            raise ValueError("Audit and plate are not the same STEP")
        definitions.append(("10_release","自动复判",
            "复核到六个孔的剩余壁高短于板厚。C 区浅腔与背腔分别占去 1.6 和 2 mm，孔壁剩 5.925 mm。",
            "点选 #41 核对两个端面，点选 #28 查看仅保留一端的辐射槽。六个连通组与 CAD 工位分别对应。",41))
    for idx,(tag,name,finding,action,focus) in enumerate(definitions):
        folder=out/tag
        path=(out/"baseline"/(tag[3:]+".json")) if idx<3 else folder/"prediction.json"
        if tag=="10_release":
            pack=release
        elif render_all:
            pack=evaluate(out,tag,f"阶段 {idx+1}  ·  {name}",load(path))
            render(doc,pack,folder)
        else:
            pack=load(folder/"audit.json")
        if pack["sha256"]!=doc["sha256"] or pack["tag"]!=tag:
            raise ValueError(f"{tag}: mismatched stage or STEP digest")
        stats=pack["summary"]
        stats.setdefault("native_labels",all(r["local_label"] for r in pack["rows"]))
        for row in pack["rows"]:
            ev=row["evidence"]
            if ev:
                row["evidence"]={k:ev[k] for k in ("patches","links","prior","prior_score","measures",
                                               "review_reasons","alternatives","competitors",
                                               "dimension_labels","measurement_notes") if k in ev}
                for link in row["evidence"].get("links",[]):
                    link.pop("geometry",None)
        for op in pack["operations"]:
            op["diff"]=op["state"]
            if op["state"]=="exact" and stats["native_labels"] and not op["fine"]:
                op["diff"]="subtype"
                for f in doc["features"][op["id"]]["face_ids"]:
                    pack["status"][f]="subtype"
        pack.update(name=name,finding=finding,action=action,focus=focus)
        stages.append(pack)
        summary.append(dict(stage=idx+1,tag=tag,name=name,masks=stats["exact"]+stats["label"],
                            **{k:stats[k] for k in ("count","exact","miss","split","merge","stock",
                               "right_family_faces","uncovered_faces","mask_f1","family_f1")},
                            fine=stats["fine"] if stats["native_labels"] else None))
    write(dest/"stages.json",summary)
    with (dest/"阶段对照.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow("阶段 目录 名称 面集完全一致 输出实例 面集与大类一致 完全漏检 错拆操作 错并实例 板坯误占 大类正确面 未覆盖面 面集F1 大类精确匹配F1 面集与细类一致".split())
        for row in summary:
            writer.writerow(row.values())
    cfg=dict(stages=stages,features=doc["features"],owners=doc["face_to_operation"],colors=COLORS,
             names=NAMES,sha256=doc["sha256"],holdout=load(out/"holdout.json")["total"],
             transforms=load(out/"roundtrip.json"))
    if extra:
        cfg["inspection"]=report
    html=read(ROOT/"scripts/plate_audit_page.html")
    html=html.replace("/*DATA*/","const audit="+encode(cfg)+",mesh="+encode(mesh(doc))+";")
    # Isolated selections may include faces on the reverse side of the
    # blank. Draw those faces two-sided so a hidden over-merge stays visible.
    raster=raster_code().replace("if(det>=-1e-8)continue;",
         "if(isolated ? Math.abs(det)<1e-8 : det>=-1e-8)continue;")
    raster=raster.replace("(-.27*nx-.43*ny-.86*det)","(det<0?1:-1)*(-.27*nx-.43*ny-.86*det)")
    html=html.replace("/*RASTER*/",raster)
    page=dest/("建模记录复核.html" if extra else "review.html")
    page.write_text(html,encoding="utf-8")
    print(page)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=DEFAULT_OUT)
    p.add_argument("--render-all",action="store_true")
    build(**vars(p.parse_args()))
