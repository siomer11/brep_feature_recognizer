"""MFCAD++ 官方独立 test 集泛化评估脚本.

核心特点：
1. 严格使用官方 train/val/test 目录划分（70:15:15），三集零件互不重叠，
   模型只在官方 train 上学习，用官方 val 选最佳轮次，最终在完全未见过的官方 test 上报告真实泛化指标；
2. 标签内嵌于 STEP 的 ADVANCED_FACE 名称，通过 OCC 按面精确映射（25 类，顺序对齐官方 feature_labels.txt）；
3. 逆频率类别权重缓解 stock 主导、弱类样本稀少；
4. 解析结果落盘缓存，可重复运行；支持小样本冒烟档与放大完整档。

用法：
    python scripts/evaluate_mfcadpp.py --train_parts 120 --val_parts 40 --test_parts 60 --epochs 30  # 冒烟
    python scripts/evaluate_mfcadpp.py --train_parts 600 --val_parts 150 --test_parts 300 --epochs 80  # 完整
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.public_benchmarks import (
    MFCADPP_25_CLASSES,
    MFCADPP_CN_NAMES,
    parse_mfcadpp_step_with_ground_truth,
)
from src.encoding.dfs_linearizer import DegreeHeuristicDFSLinearizer
from src.encoding.transformer_encoder import BRepTopologyBackbone
from src.utils.logger import get_logger

logger = get_logger("mfcadpp_eval")

NUM_CLASSES = 25
STOCK_ID = 24


# ============================================================
# 1. 选择零件（官方划分目录内按 seed 随机抽取指定数量）
# ============================================================
def select_part_ids(split_dir: Path, count: int, seed: int) -> List[str]:
    files = sorted(p.name for p in split_dir.glob("*.step"))
    if not files:
        raise FileNotFoundError(f"未在 {split_dir} 找到 STEP 文件")
    rng = random.Random(seed)
    rng.shuffle(files)
    chosen = files[: min(count, len(files))]
    return sorted(p.replace(".step", "") for p in chosen)


# ============================================================
# 2. 解析并缓存
# ============================================================
def load_or_parse(split_dir: Path, part_ids: List[str], cache_dir: Path) -> List[Dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    samples: List[Dict[str, Any]] = []
    for i, pid in enumerate(part_ids):
        cache_file = cache_dir / f"{pid}.pt"
        step_path = split_dir / f"{pid}.step"
        try:
            if cache_file.exists():
                samples.append(torch.load(cache_file, weights_only=False))
                continue
            prep, aag, gt_labels, _ = parse_mfcadpp_step_with_ground_truth(step_path)
            perm, inv_perm = DegreeHeuristicDFSLinearizer.linearize(aag)
            rec = {
                "part_name": pid,
                "step_path": str(step_path),
                "prep_inputs": prep.to_tensor_dict(device="cpu"),
                "aag_inputs": aag.to_tensor_dict(device="cpu"),
                "dfs_perm": torch.from_numpy(perm).long(),
                "dfs_inv_perm": torch.from_numpy(inv_perm).long(),
                "gt_face_labels": torch.from_numpy(gt_labels).long(),
            }
            torch.save(rec, cache_file)
            samples.append(rec)
        except Exception as e:
            logger.warning(f"跳过解析失败零件 {pid}: {e}")
        if (i + 1) % 50 == 0:
            logger.info(f"已解析 {i + 1}/{len(part_ids)}")
    return samples


# ============================================================
# 3. 迁移识别模型（五路特征融合）
# ============================================================
from src.instances.model import TransferRecognizer


def move_dict(d: dict, device: torch.device) -> dict:
    return {k: v.to(device) for k, v in d.items()}


def compute_class_weights(samples: List[Dict[str, Any]]) -> torch.Tensor:
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    for s in samples:
        counts += np.bincount(s["gt_face_labels"].numpy(), minlength=NUM_CLASSES)
    counts = np.maximum(counts, 1.0)
    weights = 1.0 / counts
    weights = weights / weights.sum() * NUM_CLASSES
    weights = np.clip(weights, 0.1, 8.0)
    return torch.tensor(weights, dtype=torch.float32)


def focal_loss(logits: torch.Tensor, targets: torch.Tensor,
               class_weights: torch.Tensor, gamma: float) -> torch.Tensor:
    """带类别权重的 Focal loss：FL = -(1-pt)^gamma * w * log(pt)，聚焦难分弱类."""
    logpt = F.log_softmax(logits, dim=-1)
    logpt = logpt.gather(1, targets.unsqueeze(1)).squeeze(1)
    pt = logpt.exp()
    w = class_weights[targets]
    loss = -((1.0 - pt) ** gamma) * w * logpt
    return loss.mean()


def compute_part_oversample_weights(samples: List[Dict[str, Any]]) -> np.ndarray:
    """零件级过采样权重：按类别频次的温和逆频率（1/sqrt）聚合到零件，含弱类的零件权重更高."""
    counts = np.zeros(NUM_CLASSES, dtype=np.float64)
    for s in samples:
        counts += np.bincount(s["gt_face_labels"].numpy(), minlength=NUM_CLASSES)
    counts = np.maximum(counts, 1.0)
    class_pull = 1.0 / np.sqrt(counts)
    class_pull = class_pull / class_pull.mean()

    weights = np.ones(len(samples), dtype=np.float64)
    for i, s in enumerate(samples):
        labels = s["gt_face_labels"].numpy()
        weights[i] = float(np.mean(class_pull[labels]))
    # 归一化为概率分布
    return weights / weights.sum()


# ============================================================
# 4. 评估指标
# ============================================================
def evaluate_split(model: nn.Module, samples: List[Dict[str, Any]], device: torch.device) -> Dict[str, Any]:
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    with torch.no_grad():
        for s in samples:
            logits = model(
                move_dict(s["prep_inputs"], device),
                move_dict(s["aag_inputs"], device),
                s["dfs_perm"].to(device),
                s["dfs_inv_perm"].to(device),
            )
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            gt = s["gt_face_labels"].numpy()
            for g, p in zip(gt, preds):
                cm[int(g), int(p)] += 1

    total = cm.sum()
    correct = np.trace(cm)
    per_class: Dict[str, Any] = {}
    f1_feats = []
    for c in range(NUM_CLASSES):
        gt_cnt = cm[c, :].sum()
        pr_cnt = cm[:, c].sum()
        tp = cm[c, c]
        prec = float(tp / max(pr_cnt, 1))
        rec = float(tp / max(gt_cnt, 1))
        f1 = float(2 * prec * rec / max(prec + rec, 1e-9))
        cname = MFCADPP_25_CLASSES[c]
        per_class[cname] = {
            "cn_name": MFCADPP_CN_NAMES.get(cname, cname),
            "gt_face_count": int(gt_cnt),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if gt_cnt > 0 and c != STOCK_ID:
            f1_feats.append(f1)

    return {
        "num_parts": len(samples),
        "total_faces": int(total),
        "face_acc": round(float(correct / max(total, 1)), 4),
        "macro_f1_feature_classes": round(float(np.mean(f1_feats)) if f1_feats else 0.0, 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


# ============================================================
# 5. 主流程
# ============================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="MFCAD++ 官方独立 test 泛化评估")
    parser.add_argument("--train_parts", type=int, default=120)
    parser.add_argument("--val_parts", type=int, default=40)
    parser.add_argument("--test_parts", type=int, default=60)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_parts", type=int, default=8)
    parser.add_argument("--tag", type=str, default="smoke", help="报告文件名后缀")
    parser.add_argument("--focal_gamma", type=float, default=0.0,
                        help="Focal loss 的 gamma，0 表示普通交叉熵，常用 2.0")
    parser.add_argument("--oversample", action="store_true",
                        help="启用弱类零件加权过采样（含稀有类的零件更易被重复抽取）")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"设备: {device}")

    data_root = PROJECT_ROOT / "data/external_benchmarks/MFCAD++/MFCAD++_dataset/step"
    cache_dir = PROJECT_ROOT / "data/processed_cache/mfcadpp"

    t0 = time.perf_counter()
    splits = {}
    for name, cnt in [("train", args.train_parts), ("val", args.val_parts), ("test", args.test_parts)]:
        ids = select_part_ids(data_root / name, cnt, args.seed)
        logger.info(f"{name}: 选取 {len(ids)} 个零件")
        splits[name] = load_or_parse(data_root / name, ids, cache_dir / name)
    train, val, test = splits["train"], splits["val"], splits["test"]
    logger.info(f"解析完成，耗时 {time.perf_counter()-t0:.1f}s；"
                f"面片 train={sum(len(s['gt_face_labels']) for s in train)} "
                f"val={sum(len(s['gt_face_labels']) for s in val)} "
                f"test={sum(len(s['gt_face_labels']) for s in test)}")

    backbone = BRepTopologyBackbone(token_dim=256).to(device)
    cadcl = PROJECT_ROOT / "checkpoints/cadcl_aligned.pt"
    if cadcl.exists():
        st = torch.load(cadcl, map_location=device, weights_only=False)
        backbone.load_state_dict(st["backbone_state_dict"])
        logger.info("已加载 CADCL 预训练 backbone")
    model = TransferRecognizer(backbone, NUM_CLASSES).to(device)

    class_weights = compute_class_weights(train).to(device)
    logger.info(f"类别权重: {[round(float(w), 2) for w in class_weights]}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    best_val_f1 = -1.0
    best_state = None
    part_probs = compute_part_oversample_weights(train) if args.oversample else None
    for ep in range(1, args.epochs + 1):
        model.train()
        if part_probs is not None:
            # 加权有放回采样：含弱类零件更可能被重复抽取，长度保持零件数
            epoch_parts = random.choices(train, weights=part_probs, k=len(train))
        else:
            epoch_parts = train[:]
            random.shuffle(epoch_parts)
        optimizer.zero_grad()
        running = 0.0
        for i, s in enumerate(epoch_parts):
            logits = model(
                move_dict(s["prep_inputs"], device),
                move_dict(s["aag_inputs"], device),
                s["dfs_perm"].to(device),
                s["dfs_inv_perm"].to(device),
            )
            targets = s["gt_face_labels"].to(device)
            if args.focal_gamma > 0:
                loss = focal_loss(logits, targets, class_weights, args.focal_gamma)
            else:
                loss = F.cross_entropy(logits, targets, weight=class_weights)
            (loss / args.batch_parts).backward()
            running += float(loss)
            if (i + 1) % args.batch_parts == 0 or (i + 1) == len(epoch_parts):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad()
        scheduler.step()

        val_m = evaluate_split(model, val, device)
        if val_m["macro_f1_feature_classes"] > best_val_f1:
            best_val_f1 = val_m["macro_f1_feature_classes"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == 1:
            logger.info(f"epoch {ep:3d} loss={running/max(len(train),1):.4f} "
                        f"val_acc={val_m['face_acc']:.4f} val_macro_f1={val_m['macro_f1_feature_classes']:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        model_ckpt = PROJECT_ROOT / "checkpoints" / f"mfcadpp_{args.tag}_best.pt"
        model_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state,
                "best_val_macro_f1": best_val_f1,
                "config": {
                    "train_parts": args.train_parts, "val_parts": args.val_parts,
                    "test_parts": args.test_parts, "epochs": args.epochs,
                    "focal_gamma": args.focal_gamma, "oversample": args.oversample,
                },
            },
            model_ckpt,
        )
        logger.info(f"最佳模型已保存: {model_ckpt}")
    test_m = evaluate_split(model, test, device)
    val_m = evaluate_split(model, val, device)
    train_m = evaluate_split(model, train, device)

    logger.info("=" * 60)
    logger.info(f"[官方 TEST 泛化] 零件={test_m['num_parts']} 面片={test_m['total_faces']}")
    logger.info(f"Face Acc={test_m['face_acc']:.4f} Macro-F1(特征类)={test_m['macro_f1_feature_classes']:.4f}")
    # 弱类：按 F1 升序
    present = [v for v in test_m["per_class"].values() if v["gt_face_count"] > 0]
    weak = sorted(present, key=lambda v: v["f1"])[:6]
    logger.info("最弱类别（按 F1 升序）：")
    for v in weak:
        logger.info(f"  {v['cn_name']:8s} gt={v['gt_face_count']:4d} P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f}")

    report = {
        "config": {
            "train_parts": args.train_parts, "val_parts": args.val_parts, "test_parts": args.test_parts,
            "epochs": args.epochs, "lr": args.lr, "seed": args.seed,
            "focal_gamma": args.focal_gamma, "oversample": args.oversample,
            "split": {"train": len(train), "val": len(val), "test": len(test)},
            "class_weights": [round(float(w), 4) for w in class_weights],
        },
        "train_summary": {k: v for k, v in train_m.items() if k != "confusion_matrix"},
        "val_summary": {k: v for k, v in val_m.items() if k != "confusion_matrix"},
        "test": test_m,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    out_file = PROJECT_ROOT / f"outputs/mfcadpp_{args.tag}_report.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info(f"报告已保存: {out_file}")


if __name__ == "__main__":
    main()
