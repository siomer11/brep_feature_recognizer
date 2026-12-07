"""Offline previews rendered from the actual STEP faces and CAD operation IDs."""

from collections import defaultdict
from html import escape
from math import ceil, floor
from pathlib import Path

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.TopAbs import TopAbs_REVERSED
from OCC.Core.TopLoc import TopLoc_Location
from PIL import Image, ImageDraw, ImageFont


COLORS = {'stock': [126, 158, 183], 'fuse': [62, 151, 158], 'cut': [74, 113, 161],
          'hole': [208, 146, 81], 'channel': [123, 108, 173]}
# Height of each horizontal inspection section in the delivered STEP coordinates.
SECTIONS = {'AUT-01': 12.5, 'MOL-10': 6.6, 'HYD-01': 12.96}


def face_color(feature):
    kind = feature['kind']
    if kind == '预览剖切面':
        return [168, 193, 205]
    if feature['operation'] == 'cut':
        if any(hint in kind for hint in ('相贯', '连通支路', '流道', '贯入', '偏轴')):
            return COLORS['channel']
        if '孔' in kind or '沉头' in kind or '沉台' in kind:
            return COLORS['hole']
    return COLORS[feature['operation']]


def tessellate(parsed, labels, size_mm):
    mesh = BRepMesh_IncrementalMesh(parsed.shape, max(.035, min(.22, size_mm*.0022)), False, .24, False)
    if not mesh.IsDone():
        raise ValueError('STEP triangulation failed')
    groups, normal_groups = defaultdict(list), defaultdict(list)
    for face, owner in zip(parsed.faces, labels):
        loc = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation(face, loc)
        if triangulation is None or triangulation.NbTriangles() == 0:
            raise ValueError('B-Rep face has no preview triangles')
        transform = loc.Transformation()
        points = np.array([triangulation.Node(i).Transformed(transform).Coord()
                           for i in range(1, triangulation.NbNodes()+1)])
        indices = np.array([triangulation.Triangle(i).Get() for i in range(1, triangulation.NbTriangles()+1)])-1
        if face.Orientation() == TopAbs_REVERSED:
            indices = indices[:, [0,2,1]]
        triangles = points[indices]
        triangle_normals = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
        vertex_normals = np.zeros_like(points)
        for corner in range(3):
            np.add.at(vertex_normals, indices[:,corner], triangle_normals)
        norms = np.linalg.norm(vertex_normals, axis=1)
        normalized = vertex_normals / np.maximum(norms[:, None], 1e-12)
        groups[owner].append(triangles)
        normal_groups[owner].append(normalized[indices])
    return {owner: (np.concatenate(triangles), np.concatenate(normal_groups[owner]))
            for owner, triangles in groups.items()}


def _view(direction):
    direction = np.array(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    right = np.cross([0, 0, 1], direction)
    right /= np.linalg.norm(right)
    up = np.cross(direction, right)
    return np.array([right, up, direction])


def render(groups, features, filename, direction=(1.25, -1.6, 1.48)):
    width, height = 480, 340
    basis = _view(direction)
    view = {owner: (triangles @ basis.T, normals @ basis.T) for owner, (triangles, normals) in groups.items()}
    xyz = np.concatenate([triangles for triangles, _ in view.values()]).reshape(-1, 3)
    center = (xyz.max(axis=0)+xyz.min(axis=0))/2
    scale = min((width-52)/np.ptp(xyz[:,0]), (height-44)/np.ptp(xyz[:,1]))
    backdrop = np.array([244, 249, 253]) - np.linspace(0, 10, height)[:, None, None]
    pixels = np.broadcast_to(backdrop, (height,width,3)).copy().astype(np.uint8)
    depth = np.full((height,width), -np.inf)
    grid_y, grid_x = np.mgrid[:height, :width]
    light = np.array([-.31,.46,.83])
    for owner, (triangles, vertex_normals) in view.items():
        normals = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
        norms = np.linalg.norm(normals, axis=1)
        valid = (norms > 1e-12) & (normals[:,2] > 1e-11)
        brightness = .47+.54*np.clip(vertex_normals[valid] @ light, 0, 1)
        base_color = np.array(face_color(features[owner]))
        projected = (triangles[valid]-center)*[scale,-scale,1]+[width/2,height/2,0]
        for coords, (q0,q1,q2) in zip(projected, brightness):
            (x0,y0,z0),(x1,y1,z1),(x2,y2,z2) = coords
            lo_x, hi_x = floor(min(x0,x1,x2)), ceil(max(x0,x1,x2))
            lo_y, hi_y = floor(min(y0,y1,y2)), ceil(max(y0,y1,y2))
            area = (y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
            if abs(area) < 1e-9:
                continue
            window = np.s_[lo_y:hi_y+1,lo_x:hi_x+1]
            x,y = grid_x[window]+.5,grid_y[window]+.5
            a = ((y1-y2)*(x-x2)+(x2-x1)*(y-y2))/area
            b = ((y2-y0)*(x-x2)+(x0-x2)*(y-y2))/area
            c = 1-a-b
            z = z0*a+z1*b+z2*c
            target = depth[window]
            hit = (a>=-1e-8) & (b>=-1e-8) & (c>=-1e-8) & (z>target)
            target[hit] = z[hit]
            intensity = q0*a[hit] + q1*b[hit] + q2*c[hit]
            pixels[window][hit] = np.clip(intensity[:,None]*base_color[None,:]+11,0,255).astype(np.uint8)
    if np.count_nonzero(np.isfinite(depth)) < 100:
        raise ValueError('Preview silhouette is empty')
    Image.fromarray(pixels).save(filename, optimize=True)


def render_section(parsed, owners, features, filename, height, size_mm):
    from types import SimpleNamespace
    from src.dataset.industrial_single_geometry import Part, box

    model = Part(parsed.shape, features[0]['kind'])
    model.features = list(features)
    model.faces = list(zip(parsed.faces, owners))
    span = 3*size_mm
    model.cut(box(-span,-span,height,2*span,2*span,span), '预览剖切面')
    faces, labels = zip(*model.faces)
    section = SimpleNamespace(shape=model.shape, faces=faces)
    render(tessellate(section, labels, size_mm), model.features, filename, (1.05,-1.2,2.4))


def write_gallery(root, rows, showcase):
    preview = root/'previews'
    examples = {row['id']: row for row in rows if row['id'] in showcase}
    font_root = Path('C:/Windows/Fonts')
    fonts = font_root/'msyh.ttc' if (font_root/'msyh.ttc').exists() else 'DejaVuSans.ttf'
    heading, body, small = [ImageFont.truetype(str(fonts), size) for size in (43,24,17)]
    sheet = Image.new('RGB',(1492,1240),'#ecf2f7')
    draw = ImageDraw.Draw(sheet)
    draw.rectangle((0,0,1492,112),fill='#142a40')
    draw.text((34,15),'工业工艺特征 · 100 件单体 STEP 测试集', fill='white',font=heading)
    draw.text((37,72),'八个领域  /  16 件演示选样  /  色彩对应 CAD 建模操作', fill='#bed8e9',font=small)
    for i, key in enumerate(showcase):
        row = examples[key]
        x,y = 28+(i%4)*365,132+(i//4)*272
        draw.rounded_rectangle((x,y,x+340,y+254),radius=11,fill='white')
        with Image.open(root/row['preview']) as image:
            sheet.paste(image.resize((340,202), Image.Resampling.LANCZOS),(x,y))
        title = row['name']
        if len(title)>13:
            title = title[:12]+'…'
        draw.text((x+12,y+204),title,font=body,fill='#142a40')
        draw.text((x+12,y+230),f"{key}    {row['face_count']} 面    {row['domain']}",font=small,fill='#4c667d')
    sheet.save(preview/'showcase.png', optimize=True)
    css = '''body{margin:0;background:#f0f4f8;color:#152d42;font:16px 'Microsoft YaHei',system-ui,sans-serif}
header{background:#142a40;color:#fff;padding:22px max(5vw,20px)}header p{color:#c4ddeb}main{max-width:1450px;margin:auto;padding:20px}
nav{display:flex;flex-wrap:wrap;gap:12px}a{color:#075b86}header a{color:#a7e4ff}h2{margin-top:32px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(265px,1fr));gap:16px}article{background:white;border-radius:12px;overflow:hidden}
article img{width:100%;display:block}article div{padding:10px 15px 15px}article p{font-size:.87em;margin:.55em 0;line-height:1.55}
article h3{margin:.25em 0;font-size:1.08rem}article menu{padding:0;margin:8px 0 0;display:flex;gap:14px}.top{max-width:1100px;width:100%}'''
    document = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
                '<meta name="viewport" content="width=device-width,initial-scale=1">',
                '<title>工业单体 STEP 测试集</title>',f'<style>{css}</style><body><header>',
                '<h1>工业单体 STEP 测试集</h1><p>100 件 · 8 个领域 · 毫米制 · CAD 操作溯源</p>',
                '<nav><a href="manifest.json">JSON 清单</a><a href="manifest.csv">CSV 清单</a>',
                '<a href="README.md">使用说明</a></nav></header><main><h2>演示选样</h2>',
                '<p>蓝灰色为毛坯，青色为并入主体的几何，金色为孔口或孔壁，紫色为连通孔道，深蓝色为槽或型腔。</p>',
                '<a href="previews/showcase.png"><img class="top" src="previews/showcase.png" alt="16 件演示样件缩略图"></a><nav>']
    by_domain = defaultdict(list)
    for row in rows:
        by_domain[row['domain_code']].append(row)
    for code, items in by_domain.items():
        document.append(f'<a href="#{code}">{escape(items[0]["domain"])} ({len(items)})</a>')
    document.append('</nav>')
    for code, items in by_domain.items():
        document.append(f'<h2 id="{code}">{escape(items[0]["domain"])}</h2><section class="grid">')
        for row in items:
            tags = '、'.join(row['feature_kinds'][:5])
            detail = f'{row["id"]} · {row["face_count"]} 面 · {row["operation_count"]} 组建模操作'
            alt_view = (f'<a href="{row["alternate_preview"]}">背面</a>' if row.get('alternate_preview') else '')
            section = (f'<a href="{row["section_preview"]}">剖面</a>' if row.get('section_preview') else '')
            document.append(f'<article><a href="{row["preview"]}"><img loading="lazy" src="{row["preview"]}" '
                            f'alt="{escape(row["name"])}"></a><div><h3>{escape(row["name"])}</h3>'
                            f'<p>{detail}</p><p>{escape(tags)}</p><menu><a href="{row["step"]}" download>STEP</a>'
                            f'<a href="{row["reference"]}">面级参考</a>{alt_view}{section}</menu></div></article>')
        document.append('</section>')
    document.append('</main></body></html>')
    (root/'index.html').write_text('\n'.join(document)+'\n', encoding='utf-8')
