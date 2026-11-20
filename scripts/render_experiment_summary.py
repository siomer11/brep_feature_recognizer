"""Render the recorded instance and pretraining experiments as a local Web page."""
from __future__ import annotations

import argparse
from html import escape
import json
from pathlib import Path


def read_named(argument: str) -> tuple[str, Path]:
    name, separator, path = argument.partition('=')
    if not separator or not name or not path:
        raise ValueError('Use NAME=PATH for each recorded run')
    return escape(name), Path(path)


def instance_rows(arguments):
    for argument in arguments:
        name, path = read_named(argument)
        report = json.loads(path.read_text(encoding='utf-8'))
        metrics = report['instances']
        scope = report.get('provenance', {}).get('source') or report.get('source', '')
        split = report.get('split', 'val')
        yield (f'<tr><th scope="row">{name}</th><td>{escape(split)}</td><td>{metrics["num_parts"]}</td>'
               f'<td>{metrics["pq"]:.4f}</td><td>{metrics["f1_50"]:.4f}</td>'
               f'<td>{metrics["f1_75"]:.4f}</td><td>{metrics["f1_exact"]:.4f}</td>'
               f'<td>{escape(scope)}</td></tr>')


def pretrain_rows(arguments):
    for argument in arguments:
        name, directory = read_named(argument)
        history = [json.loads(line) for line in (directory/'history.jsonl').read_text(encoding='utf-8').splitlines() if line]
        provenance = json.loads((directory/'provenance.json').read_text(encoding='utf-8'))
        if not history:
            continue
        yield (f'<tr><th scope="row">{name}</th><td>{len(provenance["training_parts"])}</td>'
               f'<td>{provenance["mask_ratio"]:.0%}</td><td>{len(history)}</td>'
               f'<td>{history[0]["loss"]:.4f}</td><td>{history[-1]["loss"]:.4f}</td></tr>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance', action='append', default=[], metavar='NAME=REPORT.json')
    parser.add_argument('--pretrain', action='append', default=[], metavar='NAME=RUN_DIR')
    parser.add_argument('--output', type=Path, default=Path('web/experiments.html'))
    args = parser.parse_args()
    instances = '\n'.join(instance_rows(args.instance))
    pretraining = '\n'.join(pretrain_rows(args.pretrain))
    html = f'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>B-Rep 训练实验</title><link rel="stylesheet" href="/static/style.css">
<style>main{{max-width:1160px;margin:24px auto;padding:0 18px}} .report-scroll{{overflow:auto}} table{{font-size:13px}} th,td{{padding:10px 7px;white-space:nowrap}} .panel h2{{margin-top:0;font-size:16px}} a{{color:var(--accent)}}</style></head>
<body><header class="topbar"><h1>训练实验</h1><a href="/">返回加工特征工作台</a></header><main>
<section class="panel"><h2>实例识别</h2><p>回归夹具验证训练、解码与指标流程。正式泛化结论使用冻结后的独立测试集。</p>
<div class="report-scroll"><table><thead><tr><th>模型</th><th>划分</th><th>零件数</th><th>PQ</th><th>F1 @ 0.50</th><th>F1 @ 0.75</th><th>精确面集合 F1</th><th>数据来源</th></tr></thead>
<tbody>{instances or '<tr><td colspan="8">等待实验报告</td></tr>'}</tbody></table></div></section>
<section class="panel"><h2>掩码预训练</h2><p>重建损失用于检查训练过程。预训练对识别的收益由下游实例测试衡量。</p>
<div class="report-scroll"><table><thead><tr><th>策略</th><th>训练零件</th><th>掩码比例</th><th>轮次</th><th>首轮损失</th><th>末轮损失</th></tr></thead>
<tbody>{pretraining or '<tr><td colspan="6">等待预训练报告</td></tr>'}</tbody></table></div></section>
</main></body></html>'''
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html, encoding='utf-8')


if __name__ == '__main__':
    main()
