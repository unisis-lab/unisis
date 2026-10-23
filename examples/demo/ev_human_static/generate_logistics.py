"""Offline EV logistics poses and hand contacts for the unchanged 127 second cell cycle."""
import json,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
from .kinematics import Model,SLOTS,ROOT
m=Model();out=ROOT/'unisis/app/unity/industrial_cell/EVHuman';out.mkdir(exist_ok=True)
def look(normal,up):
 z=np.asarray(normal,dtype=float);z/=np.linalg.norm(z);y=np.asarray(up,dtype=float);y-=z*np.dot(y,z);y/=np.linalg.norm(y);return np.column_stack([np.cross(y,z),y,z])
for side in ['left','right']:
 prefix='ysdh_'+side+'_'+side+'_';names=[prefix+'thumb_1_joint',prefix+'thumb_2_joint',prefix+'index_1_joint']
 def hand(a):
  values=dict(zip(names,a));values.update({prefix+f+'_1_joint':.24 for f in ['middle','ring','little']});return m.local_hand_pose(side,values),values
 def pinch_error(a):
  ts,_=hand(a);pi,ri=ts['ysdh_'+side+'_index_force_sensor'];pt,rt=ts['ysdh_'+side+'_thumb_force_sensor']
  return np.r_[(pt-pi-ri[:,2]*.0035)*100,(a-[1.2,.28,.82])*.005]
 b=np.array([m.by_name[n]['limits'] for n in names]).T;fit=least_squares(pinch_error,[1.2,.28,.82],bounds=b,max_nfev=120)
 ts,values=hand(fit.x);pi,ri=ts['ysdh_'+side+'_index_force_sensor'];pt,rt=ts['ysdh_'+side+'_thumb_force_sensor'];pp,rp=ts['ysdh_'+side+'_plam_force_sensor']
 indexBase=ts['ysdh_'+side+'_'+side+'_index_1'][0];indexTip=ts['ysdh_'+side+'_index_tip'][0];axis=indexTip-indexBase
 # Palm faces correspond to the calibrated pressure sensor frame; index points down the palm.
 normal=rp[:,2];palmR=look(normal,[0,-1,0]);pinchR=look(ri[:,2],-axis)
 m.contacts[side]=dict(pinchPoint=((pi+pt)/2).tolist(),pinchRotation=pinchR.tolist(),palmPoint=pp.tolist(),palmRotation=palmR.tolist(),pinchGap=float(np.linalg.norm(pi-pt)),closed=values)
 openTs=m.local_hand_pose(side,{prefix+'thumb_1_joint':.15,prefix+'thumb_2_joint':.05});tp,tr=openTs['ysdh_'+side+'_index_force_sensor'];m.contacts[side]['tipPoint']=tp.tolist();m.contacts[side]['tipRotation']=look(tr[:,2],[0,-1,0]).tolist()
 print('EV_HAND',side,'pinch gap mm',np.linalg.norm(pi-pt)*1000,flush=True)
stand=np.zeros(30)
for a in [1,7]:stand[a]=-.075;stand[a+3]=.15;stand[a+4]=-.075
stand[16]=stand[23]=-.12;stand[17]=.12;stand[24]=-.12;stand[19]=stand[26]=-.38
# Neutral sole height is set from actual URDF foot mesh envelope (.998m).
height=.992;neutral=m.fk(stand,height)
feet=[neutral[s+'_ankle_roll_link'][0].copy() for s in ['left','right']]
footR=[neutral[s+'_ankle_roll_link'][1].copy() for s in ['left','right']]
lo=m.bounds[0]+1e-6;hi=m.bounds[1]-1e-6
seed=stand.copy();audits=[]
def solve_pose(right,left,rightR=None,leftR=None,height_hint=.992,lean=.05,kind='palm',name=''):
 global seed
 q=seed.copy();q[0]=lean
 # Allow pelvis bending and height, keep both soles planted. The 127s timeline is not retimed.
 ids=[0]+list(range(1,14))+list(range(16,30));initial=np.r_[q[ids],height_hint]
 hlo,hhi=(.991,.993) if name in ['carry','labelHold'] or name.startswith('lift') else ((.95,1.005) if name in ['corner2','paste2','stroke2','assist2','assistStroke2'] or name.startswith('take') else (.70,1.02))
 bounds=(np.r_[lo[ids],hlo],np.r_[hi[ids],hhi]);initial=np.clip(initial,bounds[0]+1e-5,bounds[1]-1e-5)
 targets=[np.array(left),np.array(right)];sideR=[leftR,rightR]
 handValues={};handValues.update(m.contacts['left']['closed']);handValues.update(m.contacts['right']['closed'])
 offsets=[np.array(m.contacts[s][('pinch' if s=='left' and name.startswith(('corner','paste','stroke')) else kind)+'Point']) for s in ['left','right']]
 contactR=[np.array(m.contacts[s][('pinch' if s=='left' and name.startswith(('corner','paste','stroke')) else kind)+'Rotation']) for s in ['left','right']]
 def residual(a):
  q[ids]=a[:-1];ts=m.fk(q,a[-1],handValues,body_only=True);v=[]
  for j,s in enumerate(['left','right']):
   p,r=ts[s+'_wrist_pitch_link'];v.extend((p+r@offsets[j]-targets[j])*65)
   if kind=='tip' and j==1:v.extend((r@contactR[j][:,1]-np.array([0,0,1]))*2)
   if sideR[j] is not None:
    v.extend((np.cross(r@contactR[j][:,2],sideR[j][:,2]) if kind=='pinch' else r@contactR[j][:,2]-sideR[j][:,2])*18)
    v.extend(R.from_matrix(sideR[j].T@r@contactR[j]).as_rotvec()*.12)
   fp,fr=ts[s+'_ankle_roll_link'];v.extend((fp-feet[j])*90);v.extend(R.from_matrix(footR[j].T@fr).as_rotvec()*3)
   # Keep knees and pelvis behind pallet/dock front; supports are 0.39m ahead of body origin.
   knee=ts[s+'_knee_link'][0];v.append(max(0,knee[2]-(.20 if name.startswith(('corner','paste','stroke')) else .295))*100)
  v.extend((a-initial)*.025);v.append((a[-1]-height_hint)*.10)
  return np.array(v)
 best=None
 for trial in range(3):
  init=initial.copy()
  if trial:
   init[0]=.15;init[-1]=np.clip(height_hint,hlo+1e-5,hhi-1e-5)
   if name.startswith(('corner','paste','stroke')):
    for slot,value in {23:-1.3,24:-.8,25:1.4 if trial==1 else -1.4,26:-1.4,27:1.4 if trial==1 else -1.4,28:0,29:0}.items():init[ids.index(slot)]=value
  fit=least_squares(residual,init,bounds=bounds,max_nfev=180,ftol=1e-8,xtol=1e-8,gtol=1e-8)
  if best is None or np.linalg.norm(fit.fun)<np.linalg.norm(best.fun):best=fit
  rightIndex=10+(6 if sideR[0] is not None else 0)
  if max(np.linalg.norm(fit.fun[:3]),np.linalg.norm(fit.fun[rightIndex:rightIndex+3]))<.05 and np.linalg.norm(fit.fun)<.6:break
 q[ids]=best.x[:-1];h=float(best.x[-1]);ts=m.fk(q,h,handValues,body_only=True)
 handErrors=[];angles=[]
 for j,s in enumerate(['left','right']):
  p,r=ts[s+'_wrist_pitch_link'];handErrors.append(float(np.linalg.norm(p+r@offsets[j]-targets[j])))
  angles.append(float(np.arccos(np.clip(abs(np.dot(sideR[j][:,2],r@contactR[j][:,2])) if kind=='pinch' else np.dot(sideR[j][:,2],r@contactR[j][:,2]),-1,1))) if sideR[j] is not None else 0)
 footError=max(float(np.linalg.norm(ts[s+'_ankle_roll_link'][0]-feet[j])) for j,s in enumerate(['left','right']))
 result=dict(angles=q.tolist(),height=h,handError=max(handErrors),orientationError=max(angles),footError=footError)
 audits.append(dict(name=name,**{k:v for k,v in result.items() if k!='angles'}));print('EV_POSE',name,'hand mm',round(max(handErrors)*1000,2),'feet mm',round(footError*1000,2),'rot',np.round(angles,3),'height',round(h,3),flush=True)
 if max(handErrors)>.018:raise RuntimeError('unreachable '+name+' '+str(handErrors))
 if footError>.008:raise RuntimeError('unplanted feet '+name)
 seed=q.copy();return result
carryHeight=1.09;reach=.65
leftBoxR=look([1,0,0],[0,0,1]);rightBoxR=look([-1,0,0],[0,0,1])
def box_pose(y,z,h=.992,lean=.03,name=''):
 return solve_pose([.188,y,z],[-.188,y,z],rightBoxR,leftBoxR,h,lean,name=name)
cached=json.loads((out/'EVStackPoses.json').read_text())
carry=cached['carry'];pickup=cached['pickup'];placements=cached['poses'];lifts=cached['lifts'];hovers=cached['hovers'];seed=np.array(carry['angles'])
# Paper board coordinates remain the same; new stance keeps forearms outside the cabinet.
leftHold=[-.11,1.12,.36];flat=look([0,-1,0],[0,0,-1]);front=look([0,0,1],[0,1,0]);palmFront=look([0,0,1],[0,-1,0])
peel=solve_pose([.26,1.08,.26],[.016,.992,.280],None,flat,.992,.10,'pinch','peel')
hold=solve_pose([.26,1.08,.26],leftHold,None,None,.992,.03,'pinch','labelHold')
pastes=cached['pastes'];strokes=cached['labelStrokes'];corners=[]
for i,y in enumerate([.675,.935,1.195]):
 corners.append(solve_pose([.109,y+.020,.361],leftHold,None,None,.992,.03,'pinch',f'corner{i}'))
takes=[];assists=[];assistStrokes=[]
for i in range(3):
 takes.append(solve_pose((np.array(leftHold)+[.128,-.082*i,0]).tolist(),leftHold,None,None,.992,.03,'pinch',f'take{i}'))
# Left thumb/index keep the liner; free middle/ring fingers guide the sticker's left border.
leftTs=m.local_hand_pose('left',m.contacts['left']['closed'])
support=leftTs['ysdh_left_middle_force_sensor'][0]
oldPalm=m.contacts['left']['palmPoint'];oldTip=m.contacts['left']['tipPoint']
m.contacts['left']['palmPoint']=m.contacts['left']['tipPoint']=support.tolist()
for i,y in enumerate([.675,.935,1.195]):
 assists.append(solve_pose([.045,y+.012,.361],[-.018,y+.010,.361],None,None,.992,.08,'tip',f'assist{i}'))
 assistStrokes.append(solve_pose([.045,y-.038,.361],[-.018,y+.010,.361],None,None,.992,.08,'tip',f'assistStroke{i}'))
m.contacts['left']['palmPoint']=oldPalm;m.contacts['left']['tipPoint']=oldTip
linerDiscard=solve_pose([.26,1.08,.26],[-.70,.90,-.06],None,None,.992,.05,'pinch','linerDiscard')
result=dict(poses=placements,lifts=lifts,hovers=hovers,peel=peel,labelHold=hold,pastes=pastes,labelCorners=corners,labelStrokes=strokes,pickup=pickup,carry=carry,takes=takes,assists=assists,assistStrokes=assistStrokes,linerDiscard=linerDiscard)
(out/'EVStackPoses.json').write_text(json.dumps(result,separators=(',',':')))
(out/'EVHandContacts.json').write_text(json.dumps(m.contacts,separators=(',',':')))
calibration={}
for side in ['left','right']:
 c=m.contacts[side];rot=np.array(c['pinchRotation']);w,x,y,z=0,0,0,0
 qr=R.from_matrix(rot).as_quat()
 calibration[side]=dict(pinchPoint=c['pinchPoint'],pinchRotation=[qr[3],qr[0],qr[1],qr[2]],palmPoint=c['palmPoint'],palmNormal=np.array(c['palmRotation'])[:,2].tolist(),longAxis=np.array(c['palmRotation'])[:,1].tolist())
channels=[];values={};values.update(m.contacts['left']['closed']);values.update(m.contacts['right']['closed'])
for j in m.joints:
 if not j['child'].startswith('ysdh_'):continue
 angle=values.get(j['name'],0)
 if j['mimic']:angle=values.get(j['mimic'],0)*j['multiplier']+j['offset'];values[j['name']]=angle
 angle=float(np.clip(angle,*j['limits']))
 box=.30 if 'thumb_1' in j['name'] else .10 if 'thumb_2' in j['name'] else .22 if j['kind']=='revolute' else 0
 if j['mimic']:box=.22*j['multiplier']+j['offset']
 channels.append(dict(name=j['name'],angle=angle,boxAngle=float(np.clip(box,*j['limits']))))
calibration['channels']=channels
(out/'EVFingerCalibration.json').write_text(json.dumps(calibration,separators=(',',':')))

# Walking is offline leg IK, heel/toe clearance and alternating stance, not scaled G1 joints.
frames=[];q=np.array(carry['angles']);period=1.10
for frame in range(72):
 phase=frame/72
 for j,side in enumerate(['left','right']):
  t=(phase+j*.5)%1;isSwing=t<.4
  z=(-.135+.27*(t/.4)) if isSwing else (.135-.27*(t-.4)/.6)
  lift=.042*np.sin(np.pi*t/.4) if isSwing else 0
  target=feet[j]+[0,lift,z];ids=list(range(1+j*6,7+j*6));old=q[ids].copy()
  def err(a):
   q[ids]=a;p,r=m.fk(q,height,body_only=True)[side+'_ankle_roll_link'];return np.r_[(p-target)*70,R.from_matrix(footR[j].T@r).as_rotvec()*2,(a-old)*.001]
  fit=least_squares(err,np.clip(old,lo[ids]+1e-6,hi[ids]-1e-6),bounds=(lo[ids],hi[ids]),max_nfev=60);q[ids]=fit.x
 frames.append(dict(angles=q.tolist()))
bodies=[]
for i,n in enumerate(SLOTS):bodies.append(dict(name=n,parent='',joint=n,pos=[0,0,0],quat=[1,0,0,0],axis=[0,1,0] if i==0 else (m.by_name[n]['axis']@m.by_name[n]['rot']).tolist(),limits=[float(lo[i]),float(hi[i])],geoms=[]))
(out/'EVCarrier.json').write_text(json.dumps(dict(bodies=bodies,frames=frames,period=period),separators=(',',':')))
(out/'EVLogisticsVerification.json').write_text(json.dumps(dict(cycleSeconds=127,retainedStages=['pickup','loaded walk','three raised placements','empty arm swing','three peels','hand-offs','three pastes','three smoothing strokes','forklift avoidance','return loop'],poses=audits,carryHeight=carryHeight,placementReach=reach,neutralHeight=height,runtimeIK=False,policy=False),indent=2))
print('EV_LOGISTICS_POSES_OK',flush=True)
