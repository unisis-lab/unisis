"""EV humanoid FK and offline contact fitting; no runtime IK dependency."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation as R
ROOT=Path(__file__).resolve().parents[3]
SOURCE=ROOT/'examples/demo/ev_human_static/source/ev_human2.2_withHand'
URDF=SOURCE/'ev_human2.2_withHand.urdf'
C=np.array([[0,-1,0],[0,0,1],[1,0,0.]])
def arr(s):return np.fromstring(s or '0 0 0',sep=' ')
def quat(r):
 q=R.from_matrix(r).as_quat();return [q[3],q[0],q[1],q[2]]
SLOTS=['pelvis_pitch']
for side in ['left','right']:
 SLOTS += [side+'_'+s+'_joint' for s in ['hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll']]
SLOTS+=['waist_yaw_joint','head_yaw_joint','head_pitch_joint']
for side in ['left','right']:
 SLOTS += [side+'_'+s+'_joint' for s in ['shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_yaw','wrist_roll','wrist_pitch']]
class Model:
 def __init__(self):
  self.xml=ET.parse(URDF).getroot();self.links={l.get('name'):l for l in self.xml.findall('link')};self.joints=[];pending=[]
  for j in self.xml.findall('joint'):
   o=j.find('origin');lim=j.find('limit');a=j.find('axis');mi=j.find('mimic')
   pending.append(dict(name=j.get('name'),kind=j.get('type'),parent=j.find('parent').get('link'),child=j.find('child').get('link'),pos=C@arr(o.get('xyz') if o is not None else None),rot=C@R.from_euler('xyz',arr(o.get('rpy') if o is not None else None)).as_matrix()@C.T,axis=C@arr(a.get('xyz') if a is not None else None),limits=[float(lim.get('lower',0)),float(lim.get('upper',0))] if lim is not None else [0,0],mimic=mi.get('joint') if mi is not None else '',multiplier=float(mi.get('multiplier',1)) if mi is not None else 1,offset=float(mi.get('offset',0)) if mi is not None else 0))
  known={'pelvis'}
  while pending:
   old=len(pending)
   for j in pending[:]:
    if j['parent'] in known:self.joints.append(j);known.add(j['child']);pending.remove(j)
   assert len(pending)<old
  self.by_name={j['name']:j for j in self.joints};self.by_child={j['child']:j for j in self.joints}
  self.bounds=np.array([[-.42,.65]]+[self.by_name[n]['limits'] for n in SLOTS[1:]]).T
  self.closed={};self.contacts={}
 def fk(self,q=None,height=0,hands=None,body_only=False):
  q=np.zeros(30) if q is None else q;angles=dict(zip(SLOTS,q));angles.update(hands or {})
  ts={'pelvis':(np.array([0,height,0.]),R.from_rotvec([q[0],0,0]).as_matrix())}
  for j in self.joints:
   if body_only and j['child'].startswith('ysdh_'):continue
   p,r=ts[j['parent']];p=p+r@j['pos'];r=r@j['rot'];angle=angles.get(j['name'],0)
   if j['mimic']:angle=angles.get(j['mimic'],0)*j['multiplier']+j['offset'];angles[j['name']]=angle
   if j['kind']=='revolute':r=r@R.from_rotvec(-angle*j['axis']).as_matrix()
   ts[j['child']]=(p,r)
  return ts
 def local_hand_pose(self,side,values):
  ts=self.fk(hands=values);p,r=ts[side+'_wrist_pitch_link'];out={}
  for n,(v,rr) in ts.items():
   if n.startswith('ysdh_'+side):out[n]=(r.T@(v-p),r.T@rr)
  return out
