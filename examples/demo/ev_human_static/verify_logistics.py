"""Offline sampled mesh clearance checks for the actual articulated EV source."""
import json,struct
from pathlib import Path
import numpy as np
from .kinematics import Model,ROOT
m=Model();out=ROOT/'unisis/app/unity/industrial_cell/EVHuman';data=json.loads((out/'Articulated/EVArticulatedLOD.json').read_text());poses=json.loads((out/'EVStackPoses.json').read_text());geoms={}
for b in data['bodies']:
 if not any(k in b['name'] for k in ['hip_','knee_','ankle_','shoulder_','elbow_','wrist_yaw','wrist_roll']):continue
 chunks=[]
 for g in b['geoms']:
  r=(out/'Articulated'/g['lods'][0]).read_bytes();n,i=struct.unpack_from('<II',r);v=np.frombuffer(r,dtype='<f4',count=n*3,offset=8).reshape(-1,3).copy();chunks.append(v[::max(1,len(v)//8000)])
 if chunks:geoms[b['name']]=np.concatenate(chunks)
results=[]
for i in range(3):
 for kind in ['lifts','hovers','poses']:
  pose=poses[kind][i];ts=m.fk(pose['angles'],pose['height']);rootz=-1.35 if kind=='lifts' else -1.55
  palletMin=np.array([-.42,.15,-2.45-rootz]);palletMax=np.array([.42,.408,-1.95-rootz])
  # Transform yaw180 back into the world while keeping x relative to the pallet centre.
  hits=[]
  for name,v in geoms.items():
   if not any(k in name for k in ['hip_','knee_','ankle_']):continue
   p,r=ts[name];w=v@r.T+p;w[:,0]*=-1;w[:,2]*=-1;w[:,1]+=.008
   inside=np.all((w>palletMin+.003)&(w<palletMax-.003),axis=1)
   if inside.any():hits.append((name,int(inside.sum())))
  results.append(dict(stage=f'{kind}{i}',legPalletIntersections=hits))
contacts=json.loads((out/'EVHandContacts.json').read_text())
for i in range(3):
 for kind in ['pastes','labelStrokes']:
  pose=poses[kind][i];ts=m.fk(pose['angles'],pose['height']);p,r=ts['right_wrist_pitch_link'];key='tipPoint' if i==2 else 'palmPoint';point=p+r@np.array(contacts['right'][key]);results.append(dict(stage=f'{kind}{i}',contact=point.tolist(),stanceZ=-2.7))
report=dict(sampledClearances=results,policy=False,runtimeIK=False,scope='Key pose source-vertex samples; not a full swept collision proof')
(out/'EVSourceClearanceVerification.json').write_text(json.dumps(report,indent=2))
collisions=[r for r in results if r.get('legPalletIntersections')]
print('EV_CLEARANCE',len(results),'key samples,',len(collisions),'leg/pallet intersections')
if collisions:raise RuntimeError(str(collisions))
