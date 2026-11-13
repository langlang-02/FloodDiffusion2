"""Render generated targets and continuous physical tracking without altering states."""
import os
os.environ.setdefault('MUJOCO_GL', 'egl')
import argparse, json, sys, textwrap, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'momask-codes/g1_visualize'))
from replay_g1 import qpos_addresses,frame_to_qpos
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
def font(size):return ImageFont.truetype(FONT,size)


def scene(output):
    source=ROOT.parent/'MimicLite/active-adaptation/active_adaptation/assets/G1/g1_29dof_nohand/g1_29dof_nohand.xml'
    tree=ET.parse(source);xml=tree.getroot()
    xml.find('compiler').set('meshdir',str(source.parent.parent/'mjcf/meshes'))
    asset=xml.find('asset')
    ET.SubElement(asset,'texture',name='viz_grid',type='2d',builtin='checker',rgb1='.88 .90 .93',rgb2='.76 .79 .83',width='512',height='512')
    ET.SubElement(asset,'material',name='viz_floor',texture='viz_grid',texrepeat='2 2',reflectance='0')
    world=xml.find('worldbody')
    ET.SubElement(world,'geom',name='viz_plane',type='plane',size='0 0 .1',material='viz_floor',contype='0',conaffinity='0')
    ET.SubElement(world,'light',pos='0 -3 6',dir='0 .3 -1',directional='true',diffuse='.8 .8 .8',ambient='.3 .3 .3')
    visual=xml.find('visual')
    if visual is None:visual=ET.SubElement(xml,'visual')
    ET.SubElement(visual,'global',offwidth='384',offheight='320')
    tree.write(output)
    return mujoco.MjModel.from_xml_path(str(output))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);parser.add_argument('--index',type=int,required=True);parser.add_argument('--limit',type=int,default=640);a=parser.parse_args()
    base=Path(a.root);row=json.loads((base/'cohort.json').read_text())[a.index]
    out=base/'videos';out.mkdir(exist_ok=True);slug=row['slug']
    model=scene(out/f'{slug}_scene.xml');data=mujoco.MjData(model);root,joints=qpos_addresses(model)
    renderer=mujoco.Renderer(model,height=320,width=384)
    camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE;camera.azimuth=135;camera.elevation=-20;camera.distance=3.1
    option=mujoco.MjvOption()
    modes=['generated','open_clean','open_push','closed_clean','closed_push']
    labels=['Generated (no physics)','Open / no force','Open / random force','Feedback / no force','Feedback / random force']
    model_names=['sr80','noise69'];row_labels=['Self-rollout epoch 80','Gaussian-history epoch 69']
    trajectories=[];records=[]
    for name in model_names:
        d=base/f'{name}_batch{a.index//2*2}';res=json.loads((d/'result.json').read_text());lookup={r['mode']:r for r in res['records'] if r['id']==row['id']}
        reference=np.load(d/lookup['open_clean']['trajectory'])['generated20']
        trajectories.append([reference]+[np.load(d/lookup[m]['trajectory'])['native20'] for m in modes[1:]])
        records.append([None]+[lookup[m] for m in modes[1:]])
    assert all(len(x)>=a.limit and np.isfinite(x).all() for rowdata in trajectories for x in rowdata)
    np.testing.assert_array_equal(records[0][2]['events'],records[1][2]['events'])
    colors=[(48,125,220),(33,163,121),(224,113,38),(135,94,205),(214,61,94)]
    original=model.geom_rgba.copy();mask=(model.geom_bodyid!=0)&(original[:,:3].mean(1)>.35)
    width,height=1920,864
    movie=out/f'{slug}.mp4';preview=out/f'{slug}.jpg'
    with imageio.get_writer(movie,fps=20,codec='libx264',quality=8,macro_block_size=16,ffmpeg_params=['-threads','2']) as writer:
        for frame in range(a.limit):
            t=frame/20;canvas=Image.new('RGB',(width,height),(18,25,38));draw=ImageDraw.Draw(canvas)
            draw.text((14,8),row['text'],font=font(21),fill='white')
            draw.text((14,38),f't={t:05.2f}s / 32s | Same prompt, initial pose, sampling seed and force schedule | 100 N x 0.1 s',font=font(17),fill='#ccd6e5')
            for r in range(2):
                y=70+r*384
                draw.text((12,y),row_labels[r]+' | tracker remains active after low-height/failure',font=font(18),fill='#f4d997')
                for c in range(5):
                    x=c*384;motion=trajectories[r][c];value=motion[frame];record=records[r][c]
                    frame_to_qpos(model,data,value,root,joints,False,frame,20)
                    camera.lookat[:]=[value[0],value[1],.65]
                    model.geom_rgba[:]=original;model.geom_rgba[mask,:3]=np.array(colors[c])/255
                    renderer.update_scene(data,camera=camera,scene_option=option)
                    active=None
                    if record:
                        active=next((e for e in record['events'] if e['step']*.02-1e-7<=t<(e['step']+e['steps'])*.02-1e-7),None)
                    if active:
                        body=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,active['body']);pos=data.xpos[body].copy();direction=np.array(active['force'])/100
                        geom=renderer.scene.geoms[renderer.scene.ngeom]
                        mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_ARROW,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array([1,.08,.05,1]))
                        mujoco.mjv_connector(geom,mujoco.mjtGeom.mjGEOM_ARROW,.025,pos-.65*direction,pos)
                        renderer.scene.ngeom+=1
                    canvas.paste(Image.fromarray(renderer.render()),(x,y+48))
                    draw.text((x+8,y+25),labels[c],font=font(17),fill=colors[c])
                    draw.text((x+8,y+52),f'root XY: {value[0]:.2f}, {value[1]:.2f} m',font=font(13),fill='#172239',stroke_width=1,stroke_fill='white')
                    if record:
                        triggered=record['fell'] and t>=record['survival_s']
                        msg=f"Low height at {record['survival_s']:.2f}s; STILL TRACKING" if triggered else 'Tracker active'
                        draw.text((x+8,y+340),msg,font=font(12),fill='#ad1721' if triggered else '#142c44',stroke_width=1,stroke_fill='white')
                        events=record['events'];last=[e for e in events if e['step']*.02<=t]
                        note=('FORCE ON: '+active['body']) if active else (f"Last force: {last[-1]['step']*.02:.2f}s" if last else 'No force yet' if events else 'No external force')
                        draw.text((x+8,y+365),note,font=font(13),fill='#ff635b' if active else '#c3cfde')
                        if events:
                            draw.line((x+190,y+374,x+375,y+374),fill='#526174',width=2)
                            for e in events:
                                px=x+190+185*e['step']*.02/32;draw.line((px,y+369,px,y+379),fill='#dd9b65',width=2)
                            px=x+190+185*t/32;draw.ellipse((px-3,y+371,px+3,y+377),fill='white')
            draw.text((14,842),'20 fps | Same camera angle/scale; each camera follows its own root XY | States are not aligned or corrected | Low height is a flag, not termination',font=font(15),fill='#c3cfde')
            writer.append_data(np.asarray(canvas))
            if frame==min(240,a.limit-1):canvas.save(preview,quality=94)
            if frame%100==0:print(slug,frame,a.limit,flush=True)
    renderer.close()
    (out/f'{slug}.json').write_text(json.dumps(dict(prompt=row['text'],frames=a.limit,fps=20,video=str(movie),preview=str(preview),camera='each root XY followed; shared azimuth135/elevation-20/distance3.1; no state alignment',columns=modes,models=model_names),indent=2))
    print('DONE',movie,flush=True)

if __name__=='__main__':main()
