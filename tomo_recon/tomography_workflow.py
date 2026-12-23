"""Complete XRF parallel-beam tomography workflow.
Inputs: (angle, detector_row, detector_column) TIFF/array and matching angles.
Outputs: alignment, calibrated detector-plane axis, 3D SIRT/SART+TV volume.
Run `python tomography_workflow.py --help` or import run_tomography_workflow.
"""
from __future__ import annotations
import argparse
import csv
import json
import warnings

WORKFLOW_VERSION = "2026.12.14-general-v3"
from pathlib import Path
import numpy as np
import tifffile
from scipy.stats import theilslopes
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize
from align_tomography_normalized import (align_tomography_stack,
    resample_aligned_stack, normalize_frame_sums, sinogram_metrics)
from find_rotation_center import find_rotation_center, plot_center_diagnostics
from recon_tomo_tv_tilted import tomography_reconstruction

FAMILY = {'opposite':'opposite','centroid':'centroid',
          'reprojection':'fbp','negativity':'fbp'}


def _jsonable(x):
    if isinstance(x, np.ndarray): return _jsonable(x.tolist())
    if isinstance(x, np.generic): return _jsonable(x.item())
    if isinstance(x, dict): return {str(k):_jsonable(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)): return [_jsonable(v) for v in x]
    if isinstance(x, Path): return str(x)
    if isinstance(x,float) and not np.isfinite(x): return None
    return x


def _save_json(path, obj):
    path.write_text(json.dumps(_jsonable(obj),indent=2,allow_nan=False)+'\n')


def load_inputs(projections, angles, angle_unit='degree'):
    """Read arrays or TIFF and one-column .txt/.csv/.npy angle file."""
    if isinstance(projections,(str,Path)):
        projections=tifffile.imread(projections)
    if isinstance(angles,(str,Path)):
        p=Path(angles)
        angles=np.load(p,allow_pickle=False) if p.suffix.lower()=='.npy' else np.loadtxt(p,delimiter=',' if p.suffix.lower()=='.csv' else None)
    if np.iscomplexobj(projections) or np.iscomplexobj(angles):
        raise ValueError('Inputs must be real')
    p=np.asarray(projections,dtype=np.float32)
    a=np.asarray(angles,dtype=float)
    if p.ndim!=3 or len(p)<6 or min(p.shape[1:])<8 or a.shape!=(len(p),):
        raise ValueError('Expected (n_angles,ny,nx), >=6 projections, detector dimensions >=8, and 1D matching angles')
    if not np.isfinite(p).all() or not np.isfinite(a).all():
        raise ValueError('Nonfinite input data')
    if angle_unit in ('radian','rad'): a=np.rad2deg(a)
    elif angle_unit not in ('degree','deg'): raise ValueError('angle_unit must be degree or radian')
    # Preserve acquisition order and handle 360-degree wrapping. No sorting of frames.
    a=np.rad2deg(np.unwrap(np.deg2rad(a)))
    if np.unique(np.round(a,7)).size<6: raise ValueError('Need at least six distinct angles')
    return p,a


def valid_detector_mask(shape, transforms, margin=2.):
    """True where output coordinates map inside original measured FOV.
    Margin conservatively removes pixels near resampling borders.
    Transforms are output-to-input homogeneous matrices in (x,y) order.
    """
    n,h,w=shape
    m=np.asarray(transforms,dtype=float)
    if m.shape!=(n,3,3) or not np.isfinite(m).all() or not np.allclose(m[:,2,:],[0,0,1]):
        raise ValueError('Invalid affine transforms')
    if not 0<=margin<(min(h,w)-1)/2: raise ValueError('Invalid mask margin')
    yy,xx=np.indices((h,w),dtype=float)
    mask=np.empty(shape,dtype=bool)
    for i,t in enumerate(m):
        x=t[0,0]*xx+t[0,1]*yy+t[0,2]
        y=t[1,0]*xx+t[1,1]*yy+t[1,2]
        mask[i]=(x>=margin-1e-8)&(x<=w-1-margin+1e-8)&(y>=margin-1e-8)&(y<=h-1-margin+1e-8)
    return mask


def estimate_rotation_axis(stack, angles_deg, *, rows=None, n_slices=5,
        slice_half_width=2, center_options=None, axis_reference_row=None,
        rotation_center=None, axis_tilt_deg=None, fit_tolerance=1.5,
        allow_provisional=True, verbose=True, check=None):
    """Estimate centers at multiple detector rows and robustly fit a straight axis.

    Row centers use all four existing methods by default. Two FBP methods
    count as one family. A fit with weak consensus is explicitly provisional.
    Tilt is the detector-plane component only, in square-pixel coordinates.
    Manual center is defined at axis_reference_row. Both manual parameters
    bypass estimation. A manual tilt fixes the slope during the fit.
    check(), if given, is called throughout; it may raise to stop.
    """
    h,w=stack.shape[1:]
    ref=float(h//2 if axis_reference_row is None else axis_reference_row)
    if not 0<=ref<=h-1: raise ValueError('axis_reference_row outside detector')
    if not np.isfinite(fit_tolerance) or fit_tolerance<=0: raise ValueError('fit_tolerance must be positive')
    if rotation_center is not None and not 0<=float(rotation_center)<=w-1:
        raise ValueError('rotation_center outside detector')
    if axis_tilt_deg is not None and (not np.isfinite(axis_tilt_deg) or abs(axis_tilt_deg)>=90):
        raise ValueError('Invalid axis_tilt_deg')
    if rotation_center is not None and axis_tilt_deg is not None:
        slope=float(np.tan(np.deg2rad(axis_tilt_deg)))
        return dict(rotation_center=float(rotation_center),axis_tilt_deg=float(axis_tilt_deg),
            axis_reference_row=ref,slope=slope,intercept=float(rotation_center)-slope*ref,
            status='manual',warnings=[],rows=[],center_diagnostics={})
    if rows is None:
        if n_slices<3 and axis_tilt_deg is None: raise ValueError('Need at least three calibration slices to estimate tilt')
        rows=np.r_[np.linspace(.15*(h-1),.85*(h-1),n_slices),round(ref)]
        # Odd default n_slices includes middle; avoid near-duplicate central row.
        rows=np.round(rows).astype(int)
        rows=rows[(abs(rows-ref)>1)|(rows==round(ref))]
        rows=np.r_[rows,round(ref)]
    rows=np.unique(np.asarray(rows,dtype=int))
    if not len(rows) or np.any((rows<0)|(rows>=h)): raise ValueError('Invalid calibration rows')
    if axis_tilt_deg is None and len(rows)<3: raise ValueError('Need >=3 distinct rows for tilt')
    opts=dict(search_radius=25.,coarse_step=1.,fine_step=.2,max_recon_angles=60,agreement_tol=1.5)
    opts.update(center_options or {})
    forbidden={'slice_index','slice_half_width','angle_unit','return_info','verbose','check'} & opts.keys()
    if forbidden: raise ValueError('Pass these options via workflow, not center_options: '+str(forbidden))
    records=[]; diagnostics={}; messages=[]
    for row in rows:
        if verbose: print(f'Calibrating detector row {row}...',flush=True)
        record=dict(row=int(row),center=None,methods={},consensus_methods=[],families=0,
                    method_spread=None,warnings=[],used=False,residual=None)
        try:
            c,info=find_rotation_center(stack,angles_deg,slice_index=int(row),
                slice_half_width=slice_half_width,angle_unit='degree',return_info=True,verbose=False,check=check,**opts)
            if not np.isfinite(c) or not 0<=c<=w-1: raise ValueError('Center outside detector')
            diagnostics[int(row)]=info
            methods={k:float(v['center']) for k,v in info['estimates'].items()}
            family_count=len({FAMILY[k] for k in info['consensus_methods']})
            record.update(center=float(c),methods=methods,consensus_methods=info['consensus_methods'],
                families=family_count,method_spread=float(info['method_spread']),warnings=info['warnings'])
            if verbose: print(f'  center={c:.3f}, independent families={family_count}',flush=True)
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as exc:
            record['warnings']=[str(exc)]
            if verbose: print(f'  skipped: {exc}',flush=True)
        records.append(record)
    good=[r for r in records if r['center'] is not None]
    trusted=[r for r in good if r['families']>=2]
    minimum=3 if axis_tilt_deg is None else 1
    # Require spatial spread before using only trusted rows.
    sufficient=lambda rr: len(rr)>=minimum and (axis_tilt_deg is not None or np.ptp([r['row'] for r in rr])>=.2*(h-1))
    provisional=False
    if sufficient(trusted): pool=trusted
    elif sufficient(good):
        pool=good; provisional=True
        messages.append('Insufficient well-separated cross-family consensus rows; fit uses provisional single-family estimates.')
    else: raise RuntimeError('Not enough usable, well-separated rows for axis calibration. Review center search or provide manual tilt/center.')
    x=np.array([r['row'] for r in pool],float); y=np.array([r['center'] for r in pool],float)
    fixed=axis_tilt_deg is not None
    slope=float(np.tan(np.deg2rad(axis_tilt_deg))) if fixed else float(theilslopes(y,x).slope)
    center=float(np.median(y-slope*(x-ref)))
    residual=y-(center+slope*(x-ref))
    mad=1.4826*np.median(np.abs(residual-np.median(residual)))
    keep=np.abs(residual)<=max(float(fit_tolerance),2.5*mad)
    if not sufficient([r for r,k in zip(pool,keep) if k]):
        raise RuntimeError('Too few consistent calibration rows after robust fit; inspect the data or provide manual geometry.')
    # Theil-Sen again on inliers, with median intercept centered at reference row.
    if not fixed:
        fit=theilslopes(y[keep],x[keep]); slope=float(fit.slope)
        if fit.low_slope<=0<=fit.high_slope and slope!=0:
            low,high=np.rad2deg(np.arctan([fit.low_slope,fit.high_slope]))
            messages.append(f'Row centers do not measure the tilt (95% range {low:.2f} to {high:.2f} degrees); 0 is used instead of {np.rad2deg(np.arctan(slope)):.2f}.')
            slope=0.
    center=float(np.median(y[keep]-slope*(x[keep]-ref)))
    if rotation_center is not None:
        if abs(float(rotation_center)-center)>fit_tolerance:
            messages.append('Manual rotation center disagrees with fitted center.')
        center=float(rotation_center)
    tilt=float(np.rad2deg(np.arctan(slope)))
    for r,k in zip(pool,keep): r['used']=bool(k)
    for r in good: r['residual']=float(r['center']-center-slope*(r['row']-ref))
    rms=float(np.sqrt(np.mean([(r['residual'])**2 for r in records if r['used']])))
    if rms>fit_tolerance:
        provisional=True; messages.append('Axis-fit RMS exceeds fit tolerance; review geometry.')
    if any(r['used'] and r['warnings'] for r in records):
        messages.append('Some accepted rows have method or coverage warnings; inspect calibration CSV.')
        for r in records:
            if r['used'] and r['warnings']:
                messages.append(f"Row {r['row']}: "+'; '.join(r['warnings']))
        provisional=True
    if abs(tilt)>5:
        messages.append('Estimated tilt exceeds 5 degrees; row-wise center estimates may be biased by vertical mixing. Verify independently.')
        provisional=True
    if min(center+slope*(np.array([0,h-1])-ref))<0 or max(center+slope*(np.array([0,h-1])-ref))>w-1:
        messages.append('Fitted axis exits detector at one end; check truncation or fit.')
        provisional=True
    if provisional and not allow_provisional:
        raise RuntimeError('Provisional rotation axis: '+'; '.join(messages))
    return dict(rotation_center=center,axis_tilt_deg=tilt,axis_reference_row=ref,
        slope=slope,intercept=center-slope*ref,status='provisional' if provisional else 'estimated',
        fit_rms_pixels=rms,warnings=messages,rows=records,center_diagnostics=diagnostics)



def refine_axis_opposite_images(stack, angles_deg, axis, valid_mask=None,
        *, center_radius=3., tilt_radius_deg=3., max_pairs=12, tolerance_deg=2., check=None):
    """Fit reflection about a single detector-plane line to full opposite images.

    A true opposite projection is reflected across the tilted axis (mixing rows
    AND columns), not horizontally flipped row by row. The fit uses correlation
    over a fixed valid overlap across the entire search box. Returns diagnostics;
    caller decides whether to accept. Near-opposite interpolation is restricted
    to short angular gaps. No measurement is resampled for reconstruction.
    check(), if given, is called for every image pair; it may raise to stop.
    """
    a=np.asarray(angles_deg,float); order=np.argsort(a); a=a[order]
    p=np.asarray(stack)[order]; masks=np.ones(p.shape,bool) if valid_mask is None else np.asarray(valid_mask,bool)[order]
    h,w=p.shape[1:]; ref=axis['axis_reference_row']; c0=axis['rotation_center']; t0=axis['axis_tilt_deg']
    pairs=[]
    for i,t in enumerate(a):
        target=t+180.; j=np.searchsorted(a,target-1e-7)
        if j<len(a) and abs(a[j]-target)<1e-6:
            pairs.append((i,j,j,0.))
        elif j>0 and j<len(a) and max(target-a[j-1],a[j]-target)<=tolerance_deg:
            pairs.append((i,j-1,j,float((target-a[j-1])/(a[j]-a[j-1]))))
    if not pairs: return dict(accepted=False,reason='No opposite-angle image pairs')
    inds=np.unique(np.round(np.linspace(0,len(pairs)-1,min(max_pairs,len(pairs)))).astype(int)); pairs=[pairs[i] for i in inds]
    lo=np.array([max(0.,c0-center_radius),max(-89.,t0-tilt_radius_deg)])
    hi=np.array([min(w-1.,c0+center_radius),min(89.,t0+tilt_radius_deg)])
    yy,xx=np.indices((h,w),dtype=float)
    def reflect(x,y,c,tilt):
        f=np.deg2rad(tilt); co,si=np.cos(f),np.sin(f)
        dist=(x-c)*co-(y-ref)*si
        return np.array([y+2*si*dist,x-2*co*dist])
    prepared=[]
    # Sample each corner and midpoint of the small search box; keep overlap fixed.
    grid=[(c,t) for c in [lo[0],c0,hi[0]] for t in [lo[1],t0,hi[1]]]
    for i,j,k,q in pairs:
        if check is not None: check()
        other=(1-q)*p[j]+q*p[k]; other_mask=masks[j]&masks[k]
        base=masks[i].copy()
        for c,t in grid:
            coords=reflect(xx,yy,c,t)
            base &= map_coordinates(other_mask.astype(np.float32),coords,order=1,mode='constant',cval=0.,prefilter=False)>.999
        if base.sum()<max(64,.15*h*w): continue
        x=xx[base]; y=yy[base]
        first=gaussian_filter(p[i],.8)[base].astype(float); first-=first.mean()
        norm=np.linalg.norm(first)
        if norm<1e-10: continue
        prepared.append((x,y,first/norm,gaussian_filter(other,.8),other_mask))
    if not prepared: return dict(accepted=False,reason='Insufficient fixed common overlap for full-image reflection')
    def score(v):
        c,t=v; costs=[]
        for x,y,first,other,other_mask in prepared:
            if check is not None: check()
            coords=reflect(x,y,c,t)
            # Numerical guard for points between sampled search-box corners.
            if np.mean(map_coordinates(other_mask.astype(np.float32),coords,order=1,mode='constant',cval=0.,prefilter=False)>.999)<.995:
                return 2.
            b=map_coordinates(other,coords,order=1,mode='constant',cval=0.,prefilter=False).astype(float)
            b-=b.mean(); norm=np.linalg.norm(b)
            if norm>1e-10: costs.append(1.-float(first@b/norm))
        return float(np.median(costs)) if costs else 2.
    initial=score([c0,t0]); result=minimize(score,[c0,t0],method='Powell',bounds=list(zip(lo,hi)),options={'xtol':.002,'ftol':1e-8,'maxiter':35})
    v=np.asarray(result.x,float); final=score(v)
    # Require a localized, high-correlation interior solution, and improvement.
    probe=[score(np.clip(v+np.array([dc,dt]),lo,hi)) for dc,dt in [(.25,0),(-.25,0),(0,.25),(0,-.25)]]
    accepted=bool(np.isfinite(final) and final<.15 and initial-final>1e-6 and
        np.all(v-lo>.05) and np.all(hi-v>.05) and min(probe)-final>1e-7)
    return dict(accepted=accepted,center=float(v[0]),tilt_deg=float(v[1]),
        pairs_used=len(prepared),initial_correlation=1-initial,final_correlation=1-final,
        reason='Improved localized full-image reflection fit' if accepted else 'No sufficiently improved, localized high-correlation interior fit')

def _write_calibration(out, axis, make_plots):
    serial={k:v for k,v in axis.items() if k!='center_diagnostics'}
    _save_json(out/'rotation_axis.json',serial)
    fields=['row','center','opposite','centroid','reprojection','negativity','families','consensus_methods','method_spread','used','residual','warnings']
    with (out/'rotation_centers.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=fields); wr.writeheader()
        for r in axis['rows']:
            line={k:r.get(k) for k in fields}; line.update(r['methods'])
            line['consensus_methods']=';'.join(r['consensus_methods']); line['warnings']='; '.join(r['warnings']); wr.writerow(line)
    if not make_plots: return
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(5.6,6))
    records=axis['rows']
    for name in FAMILY:
        r=[z for z in records if name in z['methods']]
        if r: ax.scatter([z['methods'][name] for z in r],[z['row'] for z in r],s=16,alpha=.55,label=name)
    good=[z for z in records if z['used']]; bad=[z for z in records if z['center'] is not None and not z['used']]
    for group,marker,label in [(good,'o','Used consensus'),(bad,'x','Excluded consensus')]:
        if group: ax.scatter([r['center'] for r in group],[r['row'] for r in group],marker=marker,facecolors='none' if marker=='o' else None,s=48,label=label)
    if records:
        yy=np.linspace(min(r['row'] for r in records),max(r['row'] for r in records),100)
    else: yy=np.array([axis['axis_reference_row']-1,axis['axis_reference_row']+1])
    if 'row_fit_tilt_deg' in axis:
        ax.plot(axis['row_fit_center']+np.tan(np.deg2rad(axis['row_fit_tilt_deg']))*(yy-axis['axis_reference_row']),yy,':',label='Row-only fit')
    ax.plot(axis['intercept']+axis['slope']*yy,yy,'k--',label='Final axis'); ax.invert_yaxis()
    ax.set(xlabel='Center (zero-based detector pixel)',ylabel='Detector row',title=f"{axis['status'].capitalize()}: tilt {axis['axis_tilt_deg']:.3f} degrees")
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/'rotation_axis.png',dpi=160); plt.close(fig)
    if axis['center_diagnostics']:
        i=min(axis['center_diagnostics'],key=lambda r:abs(r-axis['axis_reference_row']))
        plot_center_diagnostics(axis['center_diagnostics'][i],filename=out/'center_diagnostics.png',show=False)
        plt.close('all')


def _plot_alignment(out, raw, aligned, mask, angles):
    import matplotlib.pyplot as plt
    h=raw.shape[1]; rows=np.unique([h//4,h//2,3*h//4]); fig,ax=plt.subplots(len(rows),2,figsize=(10,3.1*len(rows)),squeeze=False)
    for j,r in enumerate(rows):
        vmin,vmax=np.percentile(np.r_[raw[:,r,:].ravel(),aligned[:,r,:].ravel()],[0,99.5])
        if vmax<=vmin: vmax=vmin+1e-6
        for k,z in enumerate([raw,aligned]):
            ax[j,k].imshow(z[:,r,:],cmap='gray',aspect='auto',vmin=vmin,vmax=vmax)
            ax[j,k].set(title=f'{("Original","Aligned")[k]}, row {r}',xlabel='Detector column',ylabel='Acquisition frame')
    fig.tight_layout(); fig.savefig(out/'sinogram_comparison.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,3.5)); ax.plot(angles,raw.sum((1,2),dtype=np.float64),label='Original'); ax.plot(angles,aligned.sum((1,2),dtype=np.float64),label='Aligned'); ax.set(xlabel='Angle (degrees)',ylabel='Frame sum'); ax.legend(); fig.tight_layout(); fig.savefig(out/'frame_sums.png',dpi=160); plt.close(fig)


def _plot_reconstruction(out, volume, aligned, rinfo):
    import matplotlib.pyplot as plt
    z,y,x=(s//2 for s in volume.shape); fig,ax=plt.subplots(1,3,figsize=(11,4)); vmax=max(float(np.percentile(volume,99.5)),1e-12)
    for a,img,name in zip(ax,[volume[z],volume[:,y,:],volume[:,:,x]],['XY','ZX','ZY']):
        a.imshow(img,cmap='gray',vmin=0,vmax=vmax); a.set_title(name+' central slice'); a.axis('off')
    fig.tight_layout(); fig.savefig(out/'reconstruction_slices.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4)); ax.plot(np.arange(1,len(rinfo['rmse_history'])+1),rinfo['rmse_history']); ax.set(xlabel='Iteration',ylabel='Valid-ray RMSE',title='Reconstruction residual'); fig.tight_layout(); fig.savefig(out/'convergence.png',dpi=160); plt.close(fig)
    row=aligned.shape[1]//2; pred=rinfo['predicted'][:,row,:]; data=aligned[:,row,:]; valid=rinfo['valid_mask'][:,row,:]; residual=np.where(valid,pred-data,np.nan)
    vmax=max(float(np.percentile(data,99.5)),1e-12); rv=max(float(np.nanpercentile(abs(residual),99)) if valid.any() else 0,1e-12)
    fig,ax=plt.subplots(1,3,figsize=(12,4)); ax[0].imshow(np.where(valid,data,np.nan),aspect='auto',cmap='gray',vmin=0,vmax=vmax); ax[1].imshow(np.where(valid,pred,np.nan),aspect='auto',cmap='gray',vmin=0,vmax=vmax); ax[2].imshow(residual,aspect='auto',cmap='RdBu_r',vmin=-rv,vmax=rv)
    for a,name in zip(ax,['Measured','Predicted','Predicted minus measured']): a.set(title=name,xlabel='Detector column',ylabel='Acquisition frame')
    fig.tight_layout(); fig.savefig(out/'reprojection_comparison.png',dpi=160); plt.close(fig)


def _new_output_dir(path):
    """Allocate a new or empty output directory without overwriting a run."""
    path=Path(path).expanduser().resolve()
    if not path.exists() or (path.is_dir() and not any(path.iterdir())):
        path.mkdir(parents=True,exist_ok=True)
        return path
    for i in range(1,10000):
        candidate=path.with_name(f"{path.name}_{i:03d}")
        try:
            candidate.mkdir(parents=True,exist_ok=False)
            print(f"Output directory already in use; writing to {candidate}",flush=True)
            return candidate
        except FileExistsError:
            continue
    raise FileExistsError(f"Could not allocate output directory near {path}")


def _axis_policy(axis, allow_provisional, *, calibrate_only=False):
    """Warnings are NOT Python exceptions unless strict mode was requested."""
    if axis.get('status') == 'provisional':
        print("WARNING: rotation-axis calibration is provisional.",flush=True)
        for message in axis.get('warnings',[]):
            print("  -",message,flush=True)
        if not calibrate_only and not allow_provisional:
            raise RuntimeError("Strict calibration requested: provisional axis. "
                               "Review rotation_axis.json or explicitly allow provisional geometry.")
        if not calibrate_only:
            print("Continuing with the provisional axis; verify before quantitative use.",flush=True)


def _finish_reconstruction(out, aligned, a, mask, axis, summary, *,
        algorithm='sart', n_iter=30, relaxation=.5, output_size=None,
        use_gpu='auto', tv_weight=.0001, tv_iterations=5, tv_step=.05,
        positivity=True, make_plots=True, save_predicted=False, verbose=True):
    """Shared reconstruction stage for full runs and saved calibration runs."""
    if verbose:
        print(f'3/3 Tilt-aware tomography reconstruction ({algorithm.upper()}, {n_iter} iterations)',flush=True)
    summary.update(status='reconstructing',output_dir=str(out),workflow_version=WORKFLOW_VERSION)
    _save_json(out/'workflow_summary.json',summary)
    try:
        volume,rinfo=tomography_reconstruction(aligned,a,algorithm=algorithm,n_iter=n_iter,
            relaxation=relaxation,output_size=output_size,positivity=positivity,order=1,mode='constant',
            use_gpu=use_gpu,tv_weight=tv_weight,tv_iterations=tv_iterations,tv_step=tv_step,verbose=verbose,
            rotation_center=axis['rotation_center'],axis_tilt_deg=axis['axis_tilt_deg'],
            axis_reference_row=axis['axis_reference_row'],valid_mask=mask,return_info=True)
        if not np.isfinite(volume).all(): raise RuntimeError('Reconstruction contains nonfinite values')
        tifffile.imwrite(out/'reconstructed_volume.tif',volume.astype(np.float32,copy=False),photometric='minisblack',metadata={'axes':'ZYX'})
        if save_predicted: tifffile.imwrite(out/'predicted_projections.tif',rinfo['predicted'],photometric='minisblack',metadata={'axes':'QYX'})
        np.savetxt(out/'reconstruction_rmse.csv',np.c_[np.arange(1,len(rinfo['rmse_history'])+1),rinfo['rmse_history']],delimiter=',',header='iteration,rmse',comments='')
        summary.update(status='completed',volume_shape=volume.shape,used_gpu=rinfo['used_gpu'],
            relative_residual=rinfo['relative_residual'],rmse_history=rinfo['rmse_history'],
            reconstruction_valid_fraction=float(rinfo['valid_mask'].mean()))
        _save_json(out/'workflow_summary.json',summary)
        if make_plots:
            try: _plot_reconstruction(out,volume,aligned,rinfo)
            except Exception as exc:
                # The volume is already saved: a plotting failure must not erase it.
                summary.setdefault('warnings',[]).append('Reconstruction plotting failed: '+str(exc))
                _save_json(out/'workflow_summary.json',summary)
        return volume,summary
    except Exception as exc:
        summary.update(status='reconstruction_failed',error=f'{type(exc).__name__}: {exc}')
        _save_json(out/'workflow_summary.json',summary)
        raise


def resume_reconstruction(calibration_dir, *, output_dir=None, allow_provisional=True,
        rotation_center=None, axis_tilt_deg=None, axis_reference_row=None,
        algorithm='sart', n_iter=30, relaxation=.5, output_size=None,
        use_gpu='auto', tv_weight=.0001, tv_iterations=5, tv_step=.05,
        positivity=True, make_plots=True, save_predicted=False, verbose=True):
    """Resume from aligned TIFF, angles, mask and axis JSON; never re-register.

    Manual geometry overrides are optional, using the same pixel convention.
    Results go to a new folder, so calibration files remain unchanged.
    """
    src=Path(calibration_dir).expanduser().resolve()
    aligned,a=load_inputs(src/'aligned_projections.tif',src/'angles_deg.txt')
    mask=np.load(src/'valid_detector_mask.npy',allow_pickle=False)
    if mask.shape!=aligned.shape: raise ValueError('Saved mask and aligned projections have different shapes')
    mask=mask.astype(bool,copy=False)
    if not mask.reshape(len(a),-1).any(1).all(): raise ValueError('A saved frame has no valid pixels')
    axis=json.loads((src/'rotation_axis.json').read_text())
    if axis_reference_row is not None and rotation_center is None:
        # Preserve the physical line if only the reference coordinate changes.
        axis['rotation_center']+=np.tan(np.deg2rad(axis['axis_tilt_deg']))*(float(axis_reference_row)-axis['axis_reference_row'])
    for key,value in [('rotation_center',rotation_center),('axis_tilt_deg',axis_tilt_deg),('axis_reference_row',axis_reference_row)]:
        if value is not None: axis[key]=float(value)
    h,w=aligned.shape[1:]; c,t,r=(axis[k] for k in ('rotation_center','axis_tilt_deg','axis_reference_row'))
    if not np.isfinite([c,t,r]).all() or not (0<=c<=w-1 and 0<=r<=h-1 and abs(t)<90):
        raise ValueError('Invalid saved or manually supplied axis geometry')
    if rotation_center is not None or axis_tilt_deg is not None or axis_reference_row is not None:
        axis['slope']=float(np.tan(np.deg2rad(t))); axis['intercept']=c-axis['slope']*r
        if rotation_center is not None and axis_tilt_deg is not None: axis['status']='manual'
        axis.setdefault('warnings',[]).append('Manual geometry override applied during resume.')
    _axis_policy(axis,allow_provisional)
    out=_new_output_dir(output_dir or src/'reconstruction')
    if make_plots:
        import matplotlib
        matplotlib.use('Agg')
    _save_json(out/'rotation_axis.json',axis)
    summary=dict(status='calibrated',calibration_dir=str(src),input_shape=aligned.shape,
        angle_range_deg=[float(a.min()),float(a.max())],axis={k:v for k,v in axis.items() if k not in ('rows','center_diagnostics')},
        warnings=list(axis.get('warnings',[])),config=dict(algorithm=algorithm,n_iter=n_iter,relaxation=relaxation,
        output_size=output_size,use_gpu=use_gpu,tv_weight=tv_weight,tv_iterations=tv_iterations,tv_step=tv_step,
        positivity=positivity,allow_provisional=allow_provisional))
    return _finish_reconstruction(out,aligned,a,mask,axis,summary,algorithm=algorithm,n_iter=n_iter,
        relaxation=relaxation,output_size=output_size,use_gpu=use_gpu,tv_weight=tv_weight,tv_iterations=tv_iterations,
        tv_step=tv_step,positivity=positivity,make_plots=make_plots,save_predicted=save_predicted,verbose=verbose)


def run_tomography_workflow(projections, angles, *, output_dir='tomo_workflow_results',
        angle_unit='degree', alignment_method='event_affine', alignment_options=None,
        saved_transforms=None, normalize_sum=False, normalization_target='mean',
        interpolation='spline5', clip_nonnegative=True, mask_margin=2.,
        calibration_rows=None, n_calibration_slices=5, slice_half_width=2,
        center_options=None, rotation_center=None, axis_tilt_deg=None,
        axis_reference_row=None, fit_tolerance=1.5, allow_provisional=True,
        opposite_axis_refinement=True, algorithm='sart', n_iter=30, relaxation=.5, output_size=None,
        use_gpu='auto', tv_weight=.0001, tv_iterations=5, tv_step=.05,
        positivity=True, make_plots=True, save_predicted=False,
        calibrate_only=False, verbose=True):
    """Return (volume, info), or (None, info) if calibrate_only=True.

    Uses the previous event-affine/spline5 alignment, multi-method center
    estimator, and matched detector-plane tilted-axis projector. Default
    preserves smooth horizontal motion; does not assume constant frame sum.
    `alignment_method='none'` for already aligned images. Saved transforms
    must be from the identical original stack in acquisition order.
    `center_options` and `alignment_options` override module-specific settings.
    All outputs are saved in output_dir or a numbered sibling if it is not empty.
    info['output_dir'] reports the actual path.
    """
    raw,a=load_inputs(projections,angles,angle_unit); n,h,w=raw.shape
    if alignment_method not in ('event_affine','event_full_affine','translation','none'): raise ValueError('Unknown alignment method')
    if algorithm not in ('sart','sirt'): raise ValueError('Geometry-aware reconstruction supports SART or SIRT')
    if not np.isfinite([n_iter,tv_iterations,tv_weight,tv_step,relaxation]).all() or int(n_iter)!=n_iter or n_iter<1 or int(tv_iterations)!=tv_iterations or tv_iterations<0 or tv_weight<0 or tv_step<0: raise ValueError('Invalid iteration or TV settings')
    if output_size is not None and (int(output_size)!=output_size or output_size<1): raise ValueError('Invalid output_size')
    if not 0<relaxation<=1: raise ValueError('relaxation must be in (0,1]')
    out=_new_output_dir(output_dir)
    if verbose: print(f'Workflow {WORKFLOW_VERSION} | {Path(__file__).resolve()} | output: {out}',flush=True)
    if make_plots:
        import matplotlib
        matplotlib.use('Agg')
    messages=[]; d=np.diff(a); nonzero=d[np.abs(d)>1e-7]
    monotone=bool(np.all(d>=-1e-7) or np.all(d<=1e-7))
    if not monotone and saved_transforms is None and alignment_method!='none':
        raise ValueError('Registration requires neighboring angles in acquisition order. Reorder stack and angles together or provide saved transforms.')
    if len(nonzero) and (not monotone or np.max(abs(nonzero))>1.5*np.min(abs(nonzero))):
        messages.append('Angles are nonuniform or nonmonotonic; alignment/continuity metrics use frame index, not angle spacing. Verify mechanical corrections.')
    folded=np.unique(np.mod(np.round(np.mod(a,180),6),180)); gaps=np.diff(np.r_[folded,folded[0]+180]); max_gap=float(max(gaps))
    if max_gap>2*180/len(folded): messages.append(f'Uneven or limited angular coverage (largest folded gap {max_gap:.2f} deg); reconstruction and calibration may be biased.')
    if verbose: print('1/3 Alignment',flush=True)
    if saved_transforms is not None:
        transforms=np.load(saved_transforms,allow_pickle=False) if isinstance(saved_transforms,(str,Path)) else np.asarray(saved_transforms)
        aligned,ainfo=resample_aligned_stack(raw,transforms,interpolation=interpolation,clip_nonnegative=clip_nonnegative,normalize_sum=normalize_sum,normalization_target=normalization_target,return_info=True)
        source='saved_transforms'
    elif alignment_method=='none':
        transforms=np.broadcast_to(np.eye(3),(n,3,3)).copy(); aligned=raw.copy(); ainfo={'normalization':None}; source='none'
        if clip_nonnegative: np.maximum(aligned,0,out=aligned)
        if normalize_sum: aligned,ainfo['normalization']=normalize_frame_sums(aligned,target=normalization_target,return_info=True)
        messages.append('Already-aligned mode has no prior coverage mask; previously padded pixels cannot be identified automatically.')
    else:
        opts=dict(translation_strategy='preserve_smooth',smooth_spacing=35,lags=(1,2,4),registration_sigma=1.4)
        opts.update(alignment_options or {})
        conflicts={'method','interpolation','return_info','normalize_sum','normalization_target','clip_nonnegative'} & opts.keys()
        if conflicts: raise ValueError('Use top-level arguments for '+str(conflicts))
        if opts['translation_strategy']!='preserve_smooth': messages.append('Full translation may remove genuine rotation-dependent feature motion.')
        aligned,ainfo=align_tomography_stack(raw,method=alignment_method,interpolation=interpolation,normalize_sum=normalize_sum,normalization_target=normalization_target,clip_nonnegative=clip_nonnegative,return_info=True,**opts)
        transforms=ainfo['transforms']; source=alignment_method
    mask=valid_detector_mask(raw.shape,transforms,margin=mask_margin)
    if not mask.reshape(n,-1).any(1).all(): raise RuntimeError('A frame has no valid detector pixels')
    common=mask.all(0)
    if normalize_sum: messages.append('Full-frame intensity normalization assumes constant total signal; attenuation or cropping may violate this.')
    if source not in ('none','saved_transforms'): messages.append('Vertical alignment may absorb some genuine detector-row motion from a tilted axis; verify the calibrated tilt against raw data or fiducials.')
    if common.mean()<.5: messages.append('Common valid FOV is below 50%; calibration may suffer from truncation.')
    metrics={}
    try: metrics=dict(before=sinogram_metrics(raw,coverage=common),after=sinogram_metrics(aligned,coverage=common))
    except ValueError as exc: messages.append('Sinogram metric unavailable: '+str(exc))
    np.save(out/'output_to_input_transforms.npy',transforms)
    np.savetxt(out/'angles_deg.txt',a,fmt='%.10f')
    tifffile.imwrite(out/'aligned_projections.tif',aligned,photometric='minisblack',metadata={'axes':'QYX'})
    np.save(out/'valid_detector_mask.npy',mask)
    _save_json(out/'alignment.json',dict(source=source,events=ainfo.get('events'),interpolation=interpolation,normalization=ainfo.get('normalization'),coverage_fraction=float(mask.mean()),common_coverage_fraction=float(common.mean()),metrics=metrics,warnings=messages))
    if make_plots: _plot_alignment(out,raw,aligned,mask,a)
    if verbose: print('2/3 Rotation center and detector-plane tilt',flush=True)
    axis=estimate_rotation_axis(aligned,a,rows=calibration_rows,n_slices=n_calibration_slices,slice_half_width=slice_half_width,center_options=center_options,rotation_center=rotation_center,axis_tilt_deg=axis_tilt_deg,axis_reference_row=axis_reference_row,fit_tolerance=fit_tolerance,allow_provisional=True,verbose=verbose)
    if opposite_axis_refinement and rotation_center is None and axis_tilt_deg is None:
        if verbose: print('Checking full-image opposite-angle reflection...',flush=True)
        refinement=refine_axis_opposite_images(aligned,a,axis,mask)
        axis['opposite_image_refinement']=refinement
        if not refinement['accepted'] and refinement.get('pairs_used',0):
            axis['warnings'].append('Full-image opposite-angle refinement rejected: '+refinement['reason'])
        if refinement['accepted']:
            axis['row_fit_center']=axis['rotation_center']; axis['row_fit_tilt_deg']=axis['axis_tilt_deg']
            axis['rotation_center']=refinement['center']; axis['axis_tilt_deg']=refinement['tilt_deg']
            axis['slope']=float(np.tan(np.deg2rad(axis['axis_tilt_deg'])))
            axis['intercept']=axis['rotation_center']-axis['slope']*axis['axis_reference_row']
            for r in axis['rows']:
                if r['center'] is not None: r['residual']=float(r['center']-axis['intercept']-axis['slope']*r['row'])
            axis['row_fit_rms_pixels']=axis['fit_rms_pixels']
            axis['fit_rms_pixels']=float(np.sqrt(np.mean([r['residual']**2 for r in axis['rows'] if r['used']])))
            if axis['fit_rms_pixels']>fit_tolerance or abs(axis['axis_tilt_deg']-axis['row_fit_tilt_deg'])>2:
                axis['status']='provisional'; axis['warnings'].append('Full-image reflection and row fit disagree; verify geometry before quantitative use.')
    _write_calibration(out,axis,make_plots)
    messages+=axis['warnings']
    if verbose: print(f"Center={axis['rotation_center']:.4f}, reference row={axis['axis_reference_row']:.2f}, tilt={axis['axis_tilt_deg']:.4f} deg ({axis['status']})",flush=True)
    config=dict(angle_unit=angle_unit,alignment_method=alignment_method,alignment_options=alignment_options,saved_transforms=saved_transforms is not None,interpolation=interpolation,normalize_sum=normalize_sum,normalization_target=normalization_target,clip_nonnegative=clip_nonnegative,mask_margin=mask_margin,calibration_rows=calibration_rows,n_calibration_slices=n_calibration_slices,slice_half_width=slice_half_width,center_options=center_options,fit_tolerance=fit_tolerance,allow_provisional=allow_provisional,opposite_axis_refinement=opposite_axis_refinement,algorithm=algorithm,n_iter=n_iter,relaxation=relaxation,output_size=output_size,use_gpu=use_gpu,tv_weight=tv_weight,tv_iterations=tv_iterations,tv_step=tv_step,positivity=positivity)
    summary=dict(input_shape=raw.shape,angle_range_deg=[float(a.min()),float(a.max())],max_folded_gap_deg=max_gap,axis={k:v for k,v in axis.items() if k not in ('center_diagnostics','rows')},alignment_metrics=metrics,config=config,warnings=messages,status='calibrated',output_dir=str(out),workflow_version=WORKFLOW_VERSION)
    _save_json(out/'workflow_summary.json',summary)
    _axis_policy(axis,allow_provisional,calibrate_only=calibrate_only)
    if calibrate_only: return None,summary
    return _finish_reconstruction(out,aligned,a,mask,axis,summary,algorithm=algorithm,n_iter=n_iter,relaxation=relaxation,
        output_size=output_size,use_gpu=use_gpu,tv_weight=tv_weight,tv_iterations=tv_iterations,tv_step=tv_step,
        positivity=positivity,make_plots=make_plots,save_predicted=save_predicted,verbose=verbose)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('projections'); p.add_argument('angles'); p.add_argument('--output-dir',default='tomo_workflow_results')
    p.add_argument('--angle-unit',choices=['degree','radian'],default='degree'); p.add_argument('--alignment-method',choices=['event_affine','event_full_affine','translation','none'],default='event_affine')
    p.add_argument('--saved-transforms'); p.add_argument('--events',type=int,nargs='+'); p.add_argument('--interpolation',choices=['linear','cubic','spline5'],default='spline5')
    p.add_argument('--normalize-sum',action='store_true'); p.add_argument('--normalization-target',default='mean'); p.add_argument('--keep-negative',action='store_true'); p.add_argument('--mask-margin',type=float,default=2.)
    p.add_argument('--calibration-rows',nargs='+',type=int); p.add_argument('--n-calibration-slices',type=int,default=5); p.add_argument('--slice-half-width',type=int,default=2)
    p.add_argument('--center-guess',type=float); p.add_argument('--search-radius',type=float,default=25.); p.add_argument('--coarse-step',type=float,default=1.); p.add_argument('--fine-step',type=float,default=.2); p.add_argument('--max-recon-angles',type=int,default=60)
    p.add_argument('--rotation-center',type=float); p.add_argument('--axis-tilt-deg',type=float); p.add_argument('--axis-reference-row',type=float); p.add_argument('--strict-calibration',action='store_true'); p.add_argument('--no-opposite-refinement',action='store_true')
    p.add_argument('--algorithm',choices=['sirt','sart'],default='sart'); p.add_argument('--n-iter',type=int,default=30); p.add_argument('--relaxation',type=float,default=.5); p.add_argument('--output-size',type=int)
    p.add_argument('--device',choices=['auto','cpu','gpu'],default='auto'); p.add_argument('--tv-weight',type=float,default=.0001); p.add_argument('--tv-iterations',type=int,default=5); p.add_argument('--tv-step',type=float,default=.05)
    p.add_argument('--calibrate-only',action='store_true'); p.add_argument('--save-predicted',action='store_true'); p.add_argument('--no-plots',action='store_true'); args=p.parse_args()
    kw=vars(args).copy(); kw['use_gpu']={'auto':'auto','cpu':False,'gpu':True}[kw.pop('device')]; kw['make_plots']=not kw.pop('no_plots'); kw['clip_nonnegative']=not kw.pop('keep_negative'); kw['allow_provisional']=not kw.pop('strict_calibration'); kw['opposite_axis_refinement']=not kw.pop('no_opposite_refinement'); kw['alignment_options']={'events':kw.pop('events')}; kw['center_options']={k:kw.pop(k) for k in ('center_guess','search_radius','coarse_step','fine_step','max_recon_angles')}
    _,info=run_tomography_workflow(**kw); print(json.dumps(_jsonable(info),indent=2))


if __name__=='__main__': main()
