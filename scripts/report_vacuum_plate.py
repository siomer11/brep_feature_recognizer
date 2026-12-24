"""Build the offline VP-01 B-Rep inspector and render both sides from its mesh."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.TopAbs import TopAbs_REVERSED
from OCC.Core.TopLoc import TopLoc_Location
from src.parsing.step_parser import STEPParser
from scripts.generate_vacuum_plate import OUT,ROOT,NAME

def mesh_records(data):
    parsed=STEPParser(heal_topology=False).parse(OUT/data['step'])
    assert parsed.num_faces==data['face_count']
    mesh=BRepMesh_IncrementalMesh(parsed.shape,.018,False,.13,False)
    assert mesh.IsDone()
    for face,owner in zip(parsed.faces,data['face_to_operation'],strict=True):
        loc=TopLoc_Location()
        t=BRep_Tool.Triangulation(face,loc)
        assert t and t.NbTriangles()>0
        points=np.asarray([t.Node(i).Transformed(loc.Transformation()).Coord() for i in range(1,t.NbNodes()+1)])
        indices=np.asarray([t.Triangle(i).Get() for i in range(1,t.NbTriangles()+1)])-1
        if face.Orientation()==TopAbs_REVERSED:
            indices=indices[:,[0,2,1]]
        yield [points.round(5).ravel().tolist(),indices.ravel().tolist(),owner]

def export():
    def read(name):
        return json.loads((OUT/name).read_text('utf8'))
    data=read('features.json')
    assert sha256((OUT/data['step']).read_bytes()).hexdigest()==data['sha256']
    proposals=read('hole_predictions.json')
    assert data['sha256']==proposals['sha256']
    data['predictions']=proposals['predictions']
    template=Path(__file__).with_name('vacuum_plate_viewer.html').read_text('utf8')
    def js(obj):
        return json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    page=template.replace('__DATA__',js(data)).replace('__MESH__',js(list(mesh_records(data))))
    (OUT/'index.html').write_text(page,encoding='utf8')
    code=page.split('<script>')[1].split('</script>')[0]
    subprocess.run(['node','--check'],input=code.encode(),check=True)
    renderer=code.split('// BROWSER')[0]
    w,h=3100,2000
    for name,p in [('front',1.035),('back',-1.035)]:
        script=renderer+f"""
yaw=.24;pitch={p};
const arr=new Uint8ClampedArray({w*h*4});
raster({w},{h},arr);
const seen=new Set(ids);seen.delete(-1);
if(seen.size<120)throw new Error('Empty view');
process.stdout.write(Buffer.from(arr.buffer));
"""
        raw=subprocess.run(['node'],input=script.encode(),stdout=subprocess.PIPE,check=True).stdout
        assert len(raw)==w*h*4
        im=Image.frombytes('RGBA',(w,h),raw).convert('RGB')
        im.resize((w//2,h//2),Image.Resampling.LANCZOS).save(OUT/(name+'.png'))
    print('Preview complete',flush=True)

def package():
    target=ROOT/'outputs'/(NAME+'.zip')
    paths=sorted(p for p in OUT.iterdir() if p.is_file())
    with ZipFile(target,'w',compression=ZIP_DEFLATED,compresslevel=7) as z:
        for path in paths:
            z.write(path,NAME+'/'+path.name)
        for file in ('generate_vacuum_plate.py','compare_vacuum_plate.py','vacuum_plate_viewer.html','report_vacuum_plate.py'):
            z.write(ROOT/'scripts'/file,NAME+'/scripts/'+file)
    with ZipFile(target) as z:
        assert not z.testzip() and len([n for n in z.namelist() if n.endswith('.step')])==1
        assert all(z.read(NAME+'/'+p.name)==p.read_bytes() for p in paths)
    print(target,target.stat().st_size)

if __name__=='__main__':
    export()
    package()
