"""Outcome-labeled, trace-verified scientific replays from saved E185 states."""
import os
os.environ.setdefault('MUJOCO_GL','egl')
import json,shutil
from pathlib import Path
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image,ImageDraw
from .push_cohort import ROOT
MODES=("frozen_bias",)
from .benchmark import fingerprint

def run():
    rows=json.loads((ROOT/'video_records.json').read_text());out=ROOT/'videos';out.mkdir(exist_ok=True)
    selection=[(r['case'],r['method'],r['mode']) for r in rows]
    manifest=dict(selection='Recorded online and analytical-switch branches on matched fitting placements. Branch examples include alternatives the evaluated gate declined.',playback='Saved executed states, every second40ms control step at12.5fps (1x).',videos=[])
    if (out/'manifest.json').exists():
        manifest=json.loads((out/'manifest.json').read_text())
    rendered={(v['case'],v['method'],v['mode']) for v in manifest['videos']}
    for case,method,mode in selection:
        if (case,method,mode) in rendered:continue
        stem=f'{case}_{method}_{mode}';r=json.loads((ROOT/'trials'/f'{stem}.json').read_text());label='success' if r['success'] else 'failure'
        m=mujoco.MjModel.from_xml_path(str((ROOT/'states'/f'{stem}.xml').resolve()));d=mujoco.MjData(m)
        states=np.load(ROOT/'states'/f'{stem}.npz')['states'];assert len(states)==len(r['trace'])
        site=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_SITE,'grasp_center');obj=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'object')
        renderer=mujoco.Renderer(m,height=480,width=640);camera=mujoco.MjvCamera();camera.lookat[:]=[.25,0,.30];camera.distance=2.1;camera.azimuth=130;camera.elevation=-25
        file=f'{stem}_{label}.mp4';writer=imageio.get_writer(out/file,fps=12.5,codec='libx264',quality=8,macro_block_size=16);frames=0
        for i,state in enumerate(states):
            d.qpos[:]=state[:m.nq];d.qvel[:]=state[m.nq:];mujoco.mj_forward(m,d)
            np.testing.assert_allclose(d.site_xpos[site],r['trace'][i]['position'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(d.xpos[obj],r['trace'][i]['object'],atol=1e-12,rtol=0)
            if i%2:continue
            renderer.update_scene(d,camera=camera);im=Image.fromarray(renderer.render());draw=ImageDraw.Draw(im)
            draw.rectangle((0,0,640,62),fill='black');draw.text((10,6),f'E185 | {r["dof"]} joints | case {case} | {method} / {mode}',fill='white')
            draw.text((10,24),f'{label.upper()} | {r["trace"][i]["phase"]} | {(i+1)*.04:.2f}s',fill='#9cde19')
            draw.text((10,42),"Frozen recovery | "+("E120 throughout" if method=="online" else "E120 -> analytical after "+method.split("_")[-1]+" descent commands"),fill='white')
            writer.append_data(np.asarray(im));frames+=1
            if i==100:im.save(out/f'{stem}_preview.png')
        writer.close();renderer.close();reader=imageio.get_reader(out/file);assert reader.count_frames()==frames;reader.close()
        manifest['videos'].append(dict(file=file,case=case,method=method,mode=mode,success=r['success'],collision=r['collision'],frames=frames,all_saved_states_match_trace=True,sha256=fingerprint(out/file)))
        (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(file,flush=True)
    html = ['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>E185 paired replays</title>',
            '<style>body{background:#151919;color:#eff2ef;font:16px/1.5 system-ui;margin:2rem auto;max-width:1100px;padding:0 1rem} a{color:#bce9cf} section{border-top:1px solid #526258;margin-top:2rem} .clips{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:1rem} video{width:100%} figure{margin:0} figcaption{margin-bottom:.5rem}</style>',
            '<h1>Early descent on six-joint arms</h1><p>Each group replays the same initial placement. Both controllers start with E120. The analytical branch switches after the indicated number of descent commands. Videos play at simulation speed.</p><p><a href="../report.md">Technical report</a></p>']
    paired = {c['case']: c for c in json.loads((ROOT/'paired.json').read_text())} if (ROOT/'paired.json').exists() else {}
    for case in dict.fromkeys(v['case'] for v in manifest['videos']):
        html.append(f'<section><h2>Placement {case}</h2>')
        if case in paired:
            choice = paired[case]['policies']['prevention_gate']['k']
            decision = f'switched after {choice} descent commands' if choice else 'kept E120 online'
            html.append(f'<p>The prevention gate {decision}.</p>')
        html.append('<div class="clips">')
        for v in sorted((v for v in manifest['videos'] if v['case']==case), key=lambda v:(v['method']!='online',v['method'])):
            method=v['method']
            label='E120 throughout' if method=='online' else 'Analytical after '+method.split('_')[-1]+' descent commands'
            outcome='Success' if v['success'] else 'Failure'
            drift=f" · {paired[case]['policies'][method]['outcome']['peak_mm']:.2f} mm cube drift" if case in paired else ''
            html.append(f'<figure><figcaption>{label}<br>{outcome}{drift}</figcaption><video controls preload="metadata" src="{v["file"]}"></video></figure>')
        html.append('</div></section>')
    (out/'index.html').write_text('\n'.join(html),encoding='utf8');shutil.copy2(__file__,ROOT/'source'/Path(__file__).name)
    (out/'file_hashes.json').write_text(json.dumps({str(p.relative_to(out)):fingerprint(p) for p in out.rglob('*') if p.is_file() and p.name not in ('artifact_hashes.json','file_hashes.json')},indent=2))

if __name__=='__main__':run()
