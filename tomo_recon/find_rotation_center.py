"""Estimate parallel-beam tomography rotation center (zero-based pixel centers).
Dependencies: numpy, scipy, scikit-image; optional matplotlib for diagnostics.
Stack convention: (angle, y, x). Angles explicitly in degrees or radians.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.optimize import least_squares
from skimage.transform import radon, iradon


def _sample(rows, x, order=3):
    rows = np.asarray(rows, float)
    # 1-D interpolation separately: never interpolate between angles.
    return np.stack([map_coordinates(r, [x], order=order, mode='constant',
                                    cval=0., prefilter=order>1) for r in rows])


def _groups(a):
    folded = np.mod(a, 180.)
    folded[np.isclose(folded, 180., atol=1e-7)] = 0.
    folded[np.isclose(folded, 0., atol=1e-7)] = 0.
    return np.unique(np.round(folded, 7), return_inverse=True)


def _weights(a):
    u, inv = _groups(a)
    gap = np.diff(np.r_[u, u[0]+180.])
    w = (gap + np.roll(gap, 1))/2
    return w[inv]/np.bincount(inv)[inv]*len(a)/180.


def _opposites(s, a, tolerance):
    # a sorted, compare only actual opposite angles or short interpolations.
    pairs=[]
    for i, t in enumerate(a):
        target=t+180.
        if target>a[-1]+1e-7: continue
        j=np.searchsorted(a,target)
        if j<len(a) and abs(a[j]-target)<1e-7:
            pairs.append((s[i],s[j]))
        elif j>0 and j<len(a) and max(target-a[j-1],a[j]-target)<=tolerance:
            q=(target-a[j-1])/(a[j]-a[j-1])
            pairs.append((s[i],(1-q)*s[j-1]+q*s[j]))
    if not pairs: return None
    return np.stack([p[0] for p in pairs]),np.stack([p[1] for p in pairs])


def _best(grid, val):
    val=np.asarray(val,float)
    if not np.isfinite(val).any(): return None
    i=int(np.nanargmin(val)); c=float(grid[i]); edge=i==0 or i==len(grid)-1
    # Refine a local minimum with a quadratic in physical coordinates.
    if not edge and np.all(np.isfinite(val[i-1:i+2])):
        x=grid[i-1:i+2]-c
        p=np.polyfit(x,val[i-1:i+2],2)
        if p[0]>0:
            c+=float(np.clip(-p[1]/(2*p[0]),x[0],x[-1]))
    contrast=float((np.nanpercentile(val,75)-val[i])/max(abs(np.nanpercentile(val,75)),1e-12))
    return dict(center=c, at_boundary=edge, contrast=contrast, minimum=float(val[i]))


def find_rotation_center(stack, angles, slice_index=None, *, angle_unit='degree',
                         slice_half_width=0, center_guess=None, search_radius=25.,
                         coarse_step=1., fine_step=.2, max_recon_angles=90,
                         opposite_tolerance=2., registration_sigma=1.,
                         background=0., nonnegative=True, methods=('opposite','centroid','reprojection','negativity'),
                         agreement_tol=1.5, return_info=True, verbose=False, check=None):
    """Return center (float), or (center, info). Also accepts a 2-D sinogram (angle,x).

    slice_half_width averages adjacent detector rows; slice_index defaults to ny//2.
    center_guess defaults to (nx-1)/2. Search bounds are in zero-based pixel centers.
    Assumes parallel beam, mostly complete 180-degree coverage, uniform pixel pitch,
    and no severe truncation. Background is a scalar or 'edge' (per-angle median
    of outer 5% of columns; use only if those columns contain no specimen).
    No intensity normalization, registration, or smoothing of the returned slice.
    Reprojection score is held-out FBP consistency, not exact iterative likelihood.
    Nonuniform angles are angular-quadrature weighted. Negative intensity metric
    is used only when nonnegative=True. Consensus uses method families so two FBP
    scores cannot outvote both projection-domain estimators. No formal uncertainty.
    check(), if given, is called before every trial center; it may raise to stop.
    """
    arr=np.asarray(stack); a=np.asarray(angles,float)
    if arr.ndim not in (2,3) or a.ndim!=1 or len(a)!=len(arr) or len(a)<6:
        raise ValueError('Expected stack (angle,y,x) or sinogram (angle,x), with >=6 angles.')
    if angle_unit in ('radian','rad'): a=np.rad2deg(a)
    elif angle_unit not in ('degree','deg'): raise ValueError('angle_unit must be degree or radian')
    if not np.isfinite(a).all(): raise ValueError('Nonfinite angles')
    if arr.ndim==3:
        row=arr.shape[1]//2 if slice_index is None else int(slice_index)
        if not 0<=row<arr.shape[1] or slice_half_width<0: raise ValueError('Invalid slice selection')
        lo=max(0,row-int(slice_half_width)); hi=min(arr.shape[1],row+int(slice_half_width)+1)
        s=np.mean(arr[:,lo:hi,:],axis=1,dtype=float)
    else:
        row=None; s=arr.astype(float)
    if not np.isfinite(s).all(): raise ValueError('Selected sinogram contains NaN or Inf')
    if isinstance(background,str) and background=='edge':
        k=max(1,s.shape[1]//20); s-=np.median(np.c_[s[:,:k],s[:,-k:]],axis=1)[:,None]
    elif not isinstance(background,str): s-=float(background)
    else: raise ValueError('background must be a scalar or edge')
    if np.linalg.norm(s)==0: raise ValueError('Empty sinogram')
    # Sort and combine duplicate actual angles (not opposite angles).
    a, inv=np.unique(a,return_inverse=True)
    ss=np.zeros((len(a),s.shape[1])); np.add.at(ss,inv,s); s=ss/np.bincount(inv)[:,None]
    n=s.shape[1]; midpoint=(n-1)/2; guess=midpoint if center_guess is None else float(center_guess)
    if min(search_radius,coarse_step,fine_step,agreement_tol)<=0 or not 0<=guess<n: raise ValueError('Invalid search settings')
    lower=max(0.,guess-search_radius); upper=min(n-1.,guess+search_radius)
    # Fixed common overlap for reflected comparisons.
    x=np.arange(max(0,int(np.ceil(2*upper-(n-1)))),min(n-1,int(np.floor(2*lower)))+1,dtype=float)
    warnings=[]; estimates={}; curves={}; selected=set(methods)
    if selected-set(('opposite','centroid','reprojection','negativity')): raise ValueError('Unknown method')
    u,_=_groups(a); gap=np.diff(np.r_[u,u[0]+180.]); complete=len(u)>=12 and gap.max()<=30
    if not complete: warnings.append('Incomplete angular coverage: FBP scores disabled; centroid may be unreliable.')
    edge=max(1,n//20)
    if np.mean(np.abs(np.c_[s[:,:edge],s[:,-edge:]]))>.10*np.mean(np.abs(s)):
        warnings.append('Signal near detector boundaries: truncation/background may bias estimates.')
    def search(name, objective):
        def fun(c):
            if check is not None: check()
            return objective(c)
        g=np.unique(np.r_[np.arange(lower,upper,coarse_step),upper]); v=np.array([fun(c) for c in g]); b=_best(g,v)
        if b is None: return
        c0=g[np.nanargmin(v)]; g2=np.arange(max(lower,c0-coarse_step),min(upper,c0+coarse_step)+fine_step*.01,fine_step)
        g2=np.unique(np.r_[g2,min(upper,c0+coarse_step)]); g2=g2[(g2>=lower)&(g2<=upper)]
        cache={float(k):float(z) for k,z in zip(g,v)}
        for k in g2:
            if float(k) not in cache: cache[float(k)]=fun(k)
        g=np.array(sorted(cache)); v=np.array([cache[k] for k in g]); b=_best(g,v)
        estimates[name]=b; curves[name]=dict(centers=g,scores=v)
        if verbose: print(name,b,flush=True)
    if 'opposite' in selected:
        pairs=_opposites(gaussian_filter1d(s,registration_sigma,axis=1),a,opposite_tolerance)
        if pairs is None or len(x)<max(8,n//4): warnings.append('Opposite method unavailable: no matching 180-degree pairs or insufficient common overlap.')
        else:
            p,q=pairs; p=p[:,x.astype(int)]; p-=p.mean(1,keepdims=True)
            def opposite(c):
                z=_sample(q,2*c-x); z-=z.mean(1,keepdims=True)
                den=np.linalg.norm(p,axis=1)*np.linalg.norm(z,axis=1)
                valid=den>1e-12
                return float(np.median(1-(p[valid]*z[valid]).sum(1)/den[valid])) if valid.any() else np.nan
            search('opposite',opposite)
            if 'opposite' in estimates: estimates['opposite']['pairs']=len(p)
    if 'centroid' in selected:
        z=np.maximum(s,0) if nonnegative else s
        m=z.sum(1); ok=m>max(np.max(m)*.01,1e-15)
        A=np.c_[np.ones(len(a)),np.cos(np.deg2rad(a)),np.sin(np.deg2rad(a))][ok]
        if ok.sum()>=6 and np.linalg.cond(A)<100:
            mu=(z[ok]@np.arange(n))/m[ok]; init=np.linalg.lstsq(A,mu,rcond=None)[0]
            fit=least_squares(lambda p:A@p-mu,init,loss='soft_l1',f_scale=.5)
            c=float(fit.x[0]); rms=float(np.sqrt(np.mean((A@fit.x-mu)**2)))
            estimates['centroid']=dict(center=c,at_boundary=not lower<c<upper,contrast=None,rms=rms,condition=float(np.linalg.cond(A)))
            curves['centroid']=dict(angles=a[ok],measured=mu,fitted=A@fit.x)
            if verbose: print('centroid',estimates['centroid'],flush=True)
        else: warnings.append('Centroid fit ill-conditioned or insufficient positive signal.')
    # Pad to prevent additional clipping from recentering; skimage axis is N//2.
    pad=int(np.ceil(max(abs(lower-n//2),abs(upper-n//2))))+4
    N=n+2*pad; ref=N//2
    def recenter(c, data): return _sample(data,np.arange(N)-ref+c)
    def reconstruct(c,data,theta):
        shifted=recenter(c,data)*_weights(theta)[:,None]
        return iradon(shifted.T,theta=theta,output_size=N,circle=False,filter_name='ramp')
    if complete and (selected&{'reprojection','negativity'}):
        if max_recon_angles<16: raise ValueError('max_recon_angles must be >=16')
        # Select evenly distributed angular groups, keeping all equivalent angles together.
        ug,iv=_groups(a); group_ids=np.unique(np.round(np.linspace(0,len(ug)-1,min(len(ug),max_recon_angles))).astype(int))
        train_groups=group_ids[np.arange(len(group_ids))%4!=1]; test_groups=group_ids[np.arange(len(group_ids))%4==1]
        train=np.isin(iv,train_groups); test=np.isin(iv,test_groups)
        if test.sum()<3 or train.sum()<8: warnings.append('Insufficient held-out angular groups.')
        else:
            den=max(np.mean(s[test]**2),1e-20); cache={}
            def scores(c):
                if c in cache:return cache[c]
                r=reconstruct(c,s[train],a[train]); neg=float(np.sum(np.maximum(-r,0))/max(np.sum(np.abs(r)),1e-20))
                err=np.nan
                if 'reprojection' in selected:
                    pred=radon(np.maximum(r,0) if nonnegative else r,theta=a[test],circle=False).T
                    pp=_sample(pred,np.arange(n)-c+pred.shape[1]//2)
                    err=float(np.sqrt(np.mean((pp-s[test])**2)/den))
                cache[c]=(err,neg); return cache[c]
            if 'reprojection' in selected: search('reprojection',lambda c:scores(c)[0])
            if 'negativity' in selected and nonnegative: search('negativity',lambda c:scores(c)[1])
    if 'negativity' in selected and not nonnegative: warnings.append('Negativity disabled for signed images.')
    # Consensus: exclude flat objectives and boundary minima; prefer agreement across families.
    valid={k:v['center'] for k,v in estimates.items() if not v['at_boundary'] and np.isfinite(v['center']) and (v['contrast'] is None or v['contrast']>1e-3)}
    if not valid: raise RuntimeError('No reliable interior center estimates; enlarge search or check data.')
    for k in estimates:
        if k not in valid: warnings.append(f'{k}: boundary minimum or flat objective; excluded from consensus.')
    fam={'opposite':'opposite','centroid':'centroid','reprojection':'fbp','negativity':'fbp'}
    # Find a consensus cluster with the most independent method families, then tightness.
    clusters=[]
    for v in valid.values():
        group={k:z for k,z in valid.items() if v<=z<=v+agreement_tol}
        families={fam[k] for k in group}; spread=np.ptp(list(group.values())) if len(group)>1 else 0
        clusters.append((len(families),len(group),-spread,group))
    group=max(clusters,key=lambda t:t[:3])[3]
    family_values={f:float(np.median([z for k,z in group.items() if fam[k]==f])) for f in {fam[k] for k in group}}
    if len(family_values)<2:
        # Prefer direct opposite symmetry, then held-out reprojection, then centroid.
        priority=('opposite','reprojection','centroid','negativity')
        k=next(k for k in priority if k in valid); center=float(valid[k]); group={k:center}
        warnings.append('No cross-family agreement; selected a provisional center by method priority.')
    else: center=float(np.median(list(family_values.values())))
    excluded=[k for k in valid if k not in group]
    if excluded: warnings.append('Disagreeing methods excluded: '+', '.join(excluded))
    if len(family_values)>=2 and np.ptp(list(valid.values()))>agreement_tol:
        warnings.append('Method disagreement is larger than the agreement tolerance; review the candidate reconstructions.')
    if len(u)<12 or not complete: warnings.append('Limited-angle result is provisional.')
    info=dict(center=center,slice_index=row,sinogram=s,angles_deg=a,estimates=estimates,curves=curves,
              consensus_methods=list(group),method_spread=float(np.ptp(list(group.values()))),warnings=warnings,
              search_bounds=(lower,upper),reference_center=midpoint)
    if complete: info['reconstruction']=reconstruct(center,s,a)
    return (center,info) if return_info else center


def plot_center_diagnostics(info, filename=None, show=True):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(11,8))
    s=info['sinogram']; ax[0,0].imshow(s,aspect='auto',cmap='gray'); ax[0,0].axvline(info['center'],color='orange'); ax[0,0].set(title='Selected sinogram',xlabel='Detector x',ylabel='Sorted angle index')
    for k,v in info['curves'].items():
        if 'centers' in v:
            y=v['scores']; yy=(y-np.nanmin(y))/max(np.nanmax(y)-np.nanmin(y),1e-15)
            ax[0,1].plot(v['centers'],yy,'.-',label=k)
        else:
            ax[1,0].plot(v['angles'],v['measured'],'.',label='measured'); ax[1,0].plot(v['angles'],v['fitted'],label='fit'); ax[1,0].legend()
    ax[0,1].axvline(info['center'],color='k',ls='--'); ax[0,1].set(title='Candidate scores (rescaled)',xlabel='Center (pixels)',ylabel='Relative cost'); ax[0,1].legend()
    ax[1,0].set(title='Projection centroid',xlabel='Angle (degrees)',ylabel='Centroid (pixels)')
    if 'reconstruction' in info: ax[1,1].imshow(info['reconstruction'],cmap='gray'); ax[1,1].set_title(f"FBP, center={info['center']:.3f}")
    ax[1,1].axis('off'); fig.tight_layout()
    if filename: fig.savefig(filename,dpi=160)
    if show: plt.show()
    else: plt.close(fig)
    return fig


if __name__=='__main__':
    import argparse, tifffile
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stack'); p.add_argument('angles',help='one-column text or .npy angle list'); p.add_argument('--angle-unit',choices=['degree','radian'],default='degree'); p.add_argument('--slice',type=int); p.add_argument('--slice-half-width',type=int,default=0); p.add_argument('--guess',type=float); p.add_argument('--radius',type=float,default=25); p.add_argument('--figure',default='rotation_center_diagnostics.png'); p.add_argument('--show',action='store_true'); args=p.parse_args()
    theta=np.load(args.angles) if args.angles.endswith('.npy') else np.loadtxt(args.angles)
    c,info=find_rotation_center(tifffile.imread(args.stack),theta,slice_index=args.slice,angle_unit=args.angle_unit,slice_half_width=args.slice_half_width,center_guess=args.guess,search_radius=args.radius,verbose=True)
    print('Recommended center:',c); print('Consensus:',info['consensus_methods']); print('Warnings:',info['warnings']); plot_center_diagnostics(info,args.figure,show=args.show)
