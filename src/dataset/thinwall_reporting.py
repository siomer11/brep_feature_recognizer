"""Write the offline gallery and source notes for the thin-wall cohort."""

from html import escape
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def sheet(root, rows):
    ncols, tile_w, tile_h, margin = 5, 283, 248, 20
    nrows = (len(rows)+ncols-1)//ncols
    width = ncols*(tile_w+margin)+margin
    image = Image.new('RGB',(width, 102+nrows*(tile_h+margin)), '#e9f0f5')
    draw = ImageDraw.Draw(image)
    font = Path('C:/Windows/Fonts/msyh.ttc')
    family = str(font) if font.exists() else 'DejaVuSans.ttf'
    title, medium, small = [ImageFont.truetype(family,n) for n in (33,18,16)]
    draw.rectangle((0,0,width,86),fill='#142a40')
    draw.text((20,10), '工业原型 · 薄壁工件测试集',font=title,fill='#ffffff')
    draw.text((23,55), 'STEP 几何测点与原型资料可在离线图册逐件核对',font=small,fill='#bed8e9')
    for i, row in enumerate(rows):
        x,y = margin+i%ncols*(tile_w+margin), 100+i//ncols*(tile_h+margin)
        draw.rounded_rectangle((x,y,x+tile_w,y+tile_h),radius=10,fill='#ffffff')
        with Image.open(root/row['preview']) as render:
            image.paste(render.resize((tile_w,200), Image.Resampling.LANCZOS),(x,y))
        label = row['name']
        while draw.textlength(label,font=medium)>tile_w-30:
            label = label[:-2]+'…'
        draw.text((x+10,y+202),label,font=medium,fill='#142a40')
        stat = f'{row["id"]}   {row["measured_minimum_of_sampled_walls_mm"]:.3f} mm   ·   {row["face_count"]} 面'
        draw.text((x+10,y+226),stat,font=small,fill='#415f78')
    image.save(root/'previews'/'contact.png',optimize=True)


def write_gallery(root, rows):
    sheet(root,rows)
    css = '''body{margin:0;background:#edf3f7;color:#182e43;font:16px/1.6 'Microsoft YaHei',system-ui,sans-serif}
header{background:#142a40;color:#fff;padding:1.2rem max(4vw,16px)}header a{color:#afdff5}header p{max-width:60rem}
main{max-width:1240px;margin:auto;padding:1rem}a{color:#005a82}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:16px}
article{background:white;border-radius:12px;overflow:hidden}.detail{padding:10px 18px 18px}h2{font-size:1.3rem;margin:.5rem 0}
img{display:block;width:100%}.views{display:grid;grid-template-columns:1fr 1fr}.links{display:flex;flex-wrap:wrap;gap:14px}
.metric{color:#285771;font-weight:650}summary{cursor:pointer}li{margin:.35em 0}dl{margin:.5em 0}dt{font-weight:650}dd{margin:0 0 .45rem}'''
    doc = ['<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width,initial-scale=1"><title>工业原型薄壁工件</title>',
           f'<style>{css}</style></head><body><header><h1>工业原型薄壁工件</h1>',
           '<p>根据实际制造件公开资料重建的单体 STEP。每件附有来源标注、模型尺寸、壁厚测点和 B-Rep 面索引。</p>',
           '<nav class="links"><a href="previews/contact.png">缩略总览</a><a href="manifest.csv">CSV 清单</a>',
           '<a href="manifest.json">JSON 清单</a><a href="README.md">使用说明</a></nav></header><main><div class="grid">']
    for row in rows:
        name = escape(row['name'])
        rear = row.get('section_preview', row['alternate_preview'])
        rear_name = '剖面' if 'section_preview' in row else '背面'
        details = []
        for key,label in (('material','材料依据'),('fidelity','建模重现范围'),('inspection','变形及精度检查重点')):
            details.append(f'<dt>{label}</dt><dd>{escape(row[key])}</dd>')
        source_links = []
        for source in row['sources']:
            source_links.append(f'<li>{escape(source["evidence"])} <a href="{escape(source["url"],quote=True)}">'
                                f'{escape(source["title"])}</a></li>')
        measures = []
        for m in row['measurements']:
            ids = ', '.join('#'+str(i) for bound in m['boundary_faces'] for i in bound['face_ids'])
            measures.append(f'<li>{escape(m["name"])} · {m["measured_mm"]:.3f} mm · 面 {ids}</li>')
        alt = (f'<a href="{row["alternate_preview"]}">背面大图</a>' if 'section_preview' in row else '')
        doc.extend([f'<article id="{row["id"]}"><div class="views">',
                    f'<a href="{row["preview"]}"><img loading="lazy" src="{row["preview"]}" alt="{name}主视角"></a>',
                    f'<a href="{rear}"><img loading="lazy" src="{rear}" alt="{name}{rear_name}"></a>',
                    f'</div><div class="detail"><h2>{row["id"]} · {name}</h2>',
                    f'<p class="metric">已测薄壁 {row["measured_minimum_of_sampled_walls_mm"]:.3f} mm · {row["face_count"]} 个面</p>',
                    f'<p class="links"><a href="{row["step"]}" download>STEP</a>',
                    f'<a href="{row["reference"]}">面级参考</a>{alt}</p>',
                    '<dl>'+''.join(details)+'</dl>',
                    '<details open><summary>工业来源</summary><ul>'+''.join(source_links)+'</ul></details>',
                    '<details><summary>测点及对应面</summary><ul>'+''.join(measures)+'</ul></details></div></article>'])
    doc.append('</div></main></body></html>')
    (root/'index.html').write_text('\n'.join(doc)+'\n',encoding='utf-8')


def write_readme(root, rows, batch=1):
    intro = '''# 有公开工业原型的薄壁单体 STEP

数据集以公开照片、剖图、制造论文或原厂资料为依据，在 PythonOCC 中重新建模。每件为一个 B-Rep 实体，尺寸单位为毫米。公开的原型数据和自行设置的模型参数分栏记录。数据用于工艺特征识别、几何回归和演示。精度、表面质量与变形只有在公开案例有实测时才作为来源证据呈现。数据中的材料、测量建议和形貌要求供标注参考。

双击 `index.html` 离线浏览缩略图、剖面、STEP 和原型链接。`references` 中的 JSON 用 STEP 哈希、顺序从 0 开始的面 ID、记录下来的 CAD 操作及线段测点绑定几何证据。壁厚是所列测点上穿过材料的距离，腔深从指定开口基准到第一次碰到的底面计算。已测薄壁指模型测点的最小值，曲面处的局部距离取决于测线方向。实际加工精度、粗糙度和变形须结合原型报告或实物检验判定。

| 编号 | 工件 | 已测薄壁 mm | STEP 面数 |
| --- | --- | ---: | ---: |
'''
    lines = [intro]
    for row in rows:
        lines.append(f'| {row["id"]} | {row["name"]} | {row["measured_minimum_of_sampled_walls_mm"]:.3f} | {row["face_count"]} |')
    lines.extend(['','## 来源与复现范围',''])
    for row in rows:
        lines.extend([f'### {row["id"]} {row["name"]}','',row['material'],row['fidelity'],row['inspection'],''])
        for source in row['sources']:
            lines.append(f'- {source["evidence"]} [{source["title"]}]({source["url"]})')
        lines.append('')
    lines.extend(['## 复现及识别','',
                  '在仓库 `brepfr` 环境安装 Pillow 后运行以下命令，选择空输出目录。','',
                  '```powershell',
                  f'python scripts/generate_sourced_thinwall_testset.py --batch {batch} --output data/thinwall-rebuild --recognition-smoke',
                  '```','',
                  '若启用识别预检，`recognition_smoke.json` 记录当前仓库孔识别网页处理入口返回的面数和网格情况。准确率评价需要使用具体识别类表和独立复核后的标签。'])
    (root/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
