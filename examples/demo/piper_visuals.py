"""Remove hidden contact faces from PiPER display packets; URDF physics stays intact."""
import numpy as np

def remove_mount_contact_underside(payload):
    removed=0
    for link in payload['links']:
        if link['link_name']!='arm_base':continue
        for geom in link['geoms']:
            # Only the original URDF base, never the mounting plate or slider geometry.
            if geom['geom_idx']>=9000:continue
            v=np.array(geom['vertices']).reshape(-1,3);f=np.array(geom['faces']).reshape(-1,3);t=v[f]
            n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
            contact=(np.max(np.abs(t[:,:,2]),axis=1)<1e-6)&(n[:,2]<-1e-12)
            removed+=int(contact.sum());geom['faces']=f[~contact].ravel().tolist()
    return removed
