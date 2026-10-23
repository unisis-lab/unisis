"""Independent FK checks for shared paper contact and carton leading-edge contact."""
import json,numpy as np
from pathlib import Path
from .kinematics import Model,ROOT
p=ROOT/'unisis/app/unity/industrial_cell/EVHuman';d=json.loads((p/'EVStackPoses.json').read_text());c=json.loads((p/'EVHandContacts.json').read_text());m=Model();report=[]
def pinch(pose,side):
 ts=m.fk(pose['angles'],pose['height']);v,r=ts[side+'_wrist_pitch_link'];return v+r@np.array(c[side]['pinchPoint'])
source=pinch(d['peel'],'left');world=np.array([5.05,.008,-1.3])+source*np.array([-1,1,-1]);expected=np.array([5.098-.064,.999,-1.608+.028]);gap=np.linalg.norm(world-expected);assert gap<.004;report.append(dict(stage='singleLeftPickup',gap=float(gap)))
for i in range(3):
 left=pinch(d['takes'][i],'left');right=pinch(d['takes'][i],'right');gap=np.linalg.norm(right-left-np.array([.128,-.082*i,-.00035]));assert gap<.004;report.append(dict(stage=f'contactTake{i}',gap=float(gap)))
 right=pinch(d['labelCorners'][i],'right')+np.array([3.75,.008,-2.7]);expected=np.array([3.75+.045+.064,.66+.26*i+.015+.028,-2.2-.1363]);gap=np.linalg.norm(right-expected);assert gap<.008;report.append(dict(stage=f'leadingEdgeAttach{i}',gap=float(gap)))
(p/'EVFlexibleLabelContactVerification.json').write_text(json.dumps(report,indent=2));print('LABEL_CONTACTS_OK',len(report),'samples; max pickup/handover',round(max(r['gap'] for r in report if 'Attach' not in r['stage'])*1000,3),'mm; all leading edges within 8mm')
