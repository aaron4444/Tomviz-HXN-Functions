"""Conservative registration of tomography projections (angle, y, x).
Dependencies: numpy scipy opencv-python tifffile matplotlib.
Transforms map OUTPUT coordinates (x,y) to ORIGINAL input coordinates.
No angular interpolation, and one resampling of original intensities.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, affine_transform
from scipy.interpolate import BSpline
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import lsqr
try:
    import cv2
except ImportError:
    cv2 = None


def _require_cv2():
    if cv2 is None:
        raise ImportError("OpenCV is required for registration and OpenCV interpolation. "
                          "Install opencv-python. Saved transforms can still be "
                          "applied with spline5 without OpenCV.")

def _prepare(stack, sigma):
    b = np.array([cv2.GaussianBlur(np.nan_to_num(p).astype(np.float32),
                  (0,0), sigma) for p in stack])
    scale = np.maximum(np.percentile(np.abs(b),98,axis=(1,2)),1e-12)
    return np.clip(b/scale[:,None,None],-2,2).astype(np.float32)

def _ecc(a,b,affine=False):
    M=np.eye(2,3,dtype=np.float32)
    try:
        c,M=cv2.findTransformECC(a,b,M,
            cv2.MOTION_AFFINE if affine else cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-6),None,5)
        if not np.isfinite(M).all(): raise ValueError("nonfinite ECC")
        return float(c),M.astype(float)
    except (cv2.error,ValueError):
        if affine: return np.nan,np.full((2,3),np.nan)
        try:
            shift,quality=cv2.phaseCorrelate(a,b)
            M[:,2]=shift
            return float(quality),M.astype(float)
        except cv2.error: return np.nan,np.full((2,3),np.nan)

def _warp(p,M,interpolation=None):
    _require_cv2()
    if interpolation is None:
        interpolation = cv2.INTER_LINEAR
    h,w=p.shape
    return cv2.warpAffine(p,M[:2].astype(np.float32),(w,h),
             flags=interpolation|cv2.WARP_INVERSE_MAP,
             borderMode=cv2.BORDER_CONSTANT,borderValue=0)

def _validate_interpolation(interpolation):
    if interpolation not in ("linear", "cubic", "spline5"):
        raise ValueError("interpolation must be linear, cubic, or spline5")


def _warp_final(p, M, interpolation):
    """Resample original intensities; M maps output (x,y) to input (x,y)."""
    if interpolation == "spline5":
        # SciPy indexes images as (y,x), so reverse BOTH matrix axes
        # and reverse the translation vector. Do not invert M.
        return affine_transform(
            np.asarray(p, dtype=np.float32),
            matrix=M[:2, :2][::-1, ::-1],
            offset=M[:2, 2][::-1],
            output_shape=p.shape, order=5, mode="constant", cval=0.0,
            prefilter=True, output=np.float32,
        )
    _require_cv2()
    return _warp(p, M, {"linear": cv2.INTER_LINEAR,
                        "cubic": cv2.INTER_CUBIC}[interpolation])


def resample_aligned_stack(stack, transforms, interpolation="spline5",
                           clip_nonnegative=False, normalize_sum=False,
                           normalization_target="mean", return_info=False, check=None):
    """Apply saved output-to-input (x,y) transforms to ORIGINAL projections.

    No registration is performed. Spline5 uses scipy.ndimage; linear and
    cubic use OpenCV. Spline interpolation can produce negative overshoot.
    Optional clipping is applied before optional full-frame normalization.
    Returns float32; input is not modified. Do not use already aligned data.
    check(), if given, is called before every frame; it may raise to stop.
    """
    _validate_interpolation(interpolation)
    stack = np.asarray(stack, dtype=np.float32)
    transforms = np.asarray(transforms, dtype=np.float64)
    if stack.ndim != 3 or not all(stack.shape) or not np.isfinite(stack).all():
        raise ValueError("Expected finite (n_angles,ny,nx) stack")
    if transforms.shape != (len(stack), 3, 3) or not np.isfinite(transforms).all():
        raise ValueError("Expected finite transforms of shape (n_angles,3,3)")
    if not np.allclose(transforms[:, 2, :], [0., 0., 1.]):
        raise ValueError("Transforms must be affine homogeneous matrices")
    aligned = np.empty(stack.shape, dtype=np.float32)
    for i, (p, M) in enumerate(zip(stack, transforms)):
        if check is not None: check()
        aligned[i] = _warp_final(p, M, interpolation)
    if clip_nonnegative:
        np.maximum(aligned, 0, out=aligned)
    info = dict(interpolation=interpolation, clip_nonnegative=bool(clip_nonnegative),
                normalization=None)
    if normalize_sum:
        aligned, info["normalization"] = normalize_frame_sums(
            aligned, target=normalization_target, return_info=True)
    return (aligned, info) if return_info else aligned


def _geometry(b,events=None,scale_threshold=.015,shear_threshold=.012,
              max_scale=.08,max_shear=.035,full_affine=False,check=None):
    n,h,w=b.shape; center=np.array([(w-1)/2,(h-1)/2])
    pairs=[]
    for i in range(n-1):
        if check is not None: check()
        pairs.append(_ecc(b[i],b[i+1],True)[1])
    pairs=np.array(pairs)
    L=pairs[:,:,:2]; isolated=[]; unconfirmed=[]
    def exceeds(m,scale,shear): return not (abs(m[0,0]-1)<=scale and abs(m[1,0])<=shear)
    if events is None:
        # A single bad frame looks like two opposite geometry changes. If its two
        # neighbors agree with each other, it is an outlier, not an event.
        for i in range(1,n-1):
            if (exceeds(L[i-1],max_scale,max_shear) or exceeds(L[i],max_scale,max_shear)):
                if not exceeds(_ecc(b[i-1],b[i+1],True)[1],scale_threshold,shear_threshold):
                    isolated.append(i)
        # Exclude isolated shear-only estimates unless explicitly requested.
        events=np.flatnonzero((abs(L[:,0,0]-1)>scale_threshold) |
            ((abs(L[:,1,0])>shear_threshold)&(abs(L[:,0,0]-1)>.006)))+1
        events=[i for i in events if i not in isolated and i-1 not in isolated]
        # A lasting change stands out from the frame-to-frame noise and has the same size
        # when measured across a wider gap. False ones would accumulate over the stack.
        noise=1.4826*np.median(abs(L[:,0,0]-np.median(L[:,0,0])))
        def lasting(i):
            step=L[i-1,0,0]-1
            if abs(step)<6*noise or exceeds(L[i-1],max_scale,max_shear): return False
            if i<2 or i>n-2: return False    # only one frame on that side: cannot be confirmed
            wide=_ecc(b[i-2],b[i+1],True)[1][0,0]-1
            return bool(abs(wide-step)<=.5*abs(step))
        unconfirmed=[int(i) for i in events if not lasting(i)]
        events=[i for i in events if i not in unconfirmed]
    events=sorted(set(int(i) for i in events))
    if any(i<1 or i>=n for i in events): raise ValueError("event out of range")
    mats=np.tile(np.eye(3),(n,1,1)); changes=[]
    for i in range(1,n):
        mats[i]=mats[i-1]
        if i not in events: continue
        l=L[i-1]
        if not np.isfinite(l).all(): raise ValueError(f"failed affine at {i}")
        if abs(l[0,0]-1)>max_scale or abs(l[1,0])>max_shear:
            raise ValueError(f"event {i} exceeds affine limits; inspect before increasing limits")
        # Lower triangular: x magnification and y shear only.
        # Optional full event-only affine, retaining bounded small terms.
        A=np.array([[l[0,0],0.],[l[1,0],1.]])
        if full_affine:
            A[0,1]=np.clip(l[0,1],-max_shear,max_shear)
            A[1,1]=np.clip(l[1,1],.985,1.015)
        M=np.eye(3); M[:2,:2]=A;M[:2,2]=center-A@center
        mats[i]=M@mats[i-1]
        changes.append(dict(frame=i,scale=float(A[0,0]),yx_shear=float(A[1,0]),
                       xy_shear=float(A[0,1]),y_scale=float(A[1,1])))
    return mats,changes,pairs,isolated,unconfirmed

def _graph_shifts(b,lags=(1,2,4),max_shift=60.,margin=8,check=None):
    n,h,w=b.shape
    if min(h,w)<=2*margin+8: margin=0
    if margin: b=b[:,margin:-margin,margin:-margin].copy()
    edges=[]; shifts=[]; confidence=[]
    for lag in lags:
        for i in range(n-lag):
            if check is not None: check()
            c,M=_ecc(b[i],b[i+lag])
            d=M[:,2]
            if np.isfinite(d).all() and np.isfinite(c) and c>.35 and np.max(abs(d))<=max_shift:
                edges.append((i,i+lag));shifts.append(d)
                confidence.append(max(.1,min(1.,c))**2/np.sqrt(lag))
    if not edges: raise ValueError("No valid translation estimates")
    edges=np.asarray(edges); shifts=np.asarray(shifts); confidence=np.asarray(confidence)
    k=len(edges)
    D=coo_matrix((np.tile([-1.,1.],k),(np.repeat(np.arange(k),2),edges.ravel())),shape=(k,n)).tocsr()
    from scipy.sparse.csgraph import connected_components
    graph=coo_matrix((np.ones(k),(edges[:,0],edges[:,1])),shape=(n,n)).tocsr()
    if connected_components(graph,directed=False,return_labels=False)!=1:
        raise ValueError("Registration graph disconnected; inspect projections or increase max_shift")
    out=np.zeros((n,2))
    # Anchor frame zero. Robust graph reconciliation suppresses inconsistent pair matches.
    for axis in range(2):
        weights=confidence.copy()
        for _ in range(5):
            sw=np.sqrt(weights)
            out[1:,axis]=lsqr(D[:,1:].multiply(sw[:,None]),shifts[:,axis]*sw,
                              atol=1e-9,btol=1e-9)[0]
            res=D@out[:,axis]-shifts[:,axis]
            mad=max(.15,1.4826*np.median(abs(res-np.median(res))))
            weights=confidence*np.minimum(1,1.5*mad/np.maximum(abs(res),1e-9))
    return out

def _smooth_trajectory(p,events,spacing=35,jump_threshold=8.):
    """Smooth physical horizontal trajectory plus nuisance step offsets.
    Spline is a prior, not a measured motor trajectory."""
    n=len(p); t=np.arange(n,dtype=float)
    d=np.diff(p)
    # Large isolated translation jumps, plus known scale boundaries.
    jumps=set(events)|set(np.flatnonzero(abs(d)>jump_threshold)+1)
    # Avoid letting short alternating jitter define separate segment offsets:
    # explicit nuisance step basis only for jumps with sustained offset.
    persistent=[]
    for j in sorted(jumps):
        if j in events:
            persistent.append(j);continue
        left=p[max(0,j-5):j];right=p[j:min(n,j+5)]
        if min(len(left),len(right))>=2 and abs(np.median(right)-np.median(left))>jump_threshold*.65:
            persistent.append(j)
    if n<5: return np.full(n,np.median(p)),persistent
    interior=np.arange(spacing,n-1,spacing,dtype=float)
    knots=np.r_[np.repeat(0.,4),interior,np.repeat(n-1.,4)]
    B=np.asarray(BSpline.design_matrix(t,knots,3).toarray())
    J=np.column_stack([t>=j for j in persistent]).astype(float) if persistent else np.empty((n,0))
    X=np.column_stack([B,J])
    # Stabilize smooth trajectory, especially near discontinuities.
    P=np.zeros((max(0,B.shape[1]-2),X.shape[1]))
    if len(P): P[:,:B.shape[1]]=np.diff(np.eye(B.shape[1]),n=2,axis=0)
    w=np.ones(n)
    for _ in range(8):
        sw=np.sqrt(w)
        coef=np.linalg.lstsq(np.vstack([X*sw[:,None],2.*P]),
                              np.r_[p*sw,np.zeros(len(P))],rcond=None)[0]
        res=p-X@coef
        mad=max(.3,1.4826*np.median(abs(res-np.median(res))))
        w=np.minimum(1,1.5*mad/np.maximum(abs(res),1e-9))
    return B@coef[:B.shape[1]],persistent

def _align_with_geometry(stack,b,G,events,translation_strategy,smooth_spacing,
                         lags,max_shift,interpolation,check=None):
    n=len(stack)
    prepared=np.array([_warp(p,m) for p,m in zip(b,G)])
    pose=_graph_shifts(prepared,lags,max_shift,check=check)
    base=np.tile(np.median(pose,axis=0),(n,1))
    if translation_strategy=="preserve_smooth":
        base[:,0],jumps=_smooth_trajectory(pose[:,0],events,smooth_spacing)
    elif translation_strategy=="full": jumps=[]
    else: raise ValueError("translation_strategy must be preserve_smooth or full")
    correction=pose-base
    # Anchor overall offset to median (does not determine rotation center).
    correction-=np.median(correction,axis=0)
    M=G.copy()
    for i in range(n):
        T=np.eye(3);T[:2,2]=correction[i]
        M[i]=G[i]@T
    aligned=resample_aligned_stack(stack,M,interpolation=interpolation,check=check)
    coverage=np.logical_and.reduce([_warp(np.ones(stack.shape[1:],np.float32),m)>.999 for m in M])
    return aligned,dict(transforms=M,pose_xy=pose,baseline_xy=base,
                         correction_xy=correction,translation_jumps=jumps,coverage=coverage)

def normalize_frame_sums(stack, target="mean", return_info=False):
    """Scale each (y,x) frame so its full-frame sum equals a common target.

    target: 'mean' (preserves the total sum across the stack), 'median',
    'first', or a positive numeric value in the input intensity units.
    Returns float32, without modifying the input. Sums and factors are
    calculated in float64. No clipping, background subtraction or spatial
    filtering is performed. An all-zero or nonpositive-sum frame raises
    an error because it cannot be normalized to a positive target.
    """
    s = np.asarray(stack)
    if s.ndim != 3 or not all(s.shape) or np.iscomplexobj(s) or not np.isfinite(s).all():
        raise ValueError("Expected finite real (n_angles,ny,nx) stack")
    sums = np.sum(s, axis=(1, 2), dtype=np.float64)
    bad = np.flatnonzero(~np.isfinite(sums) | (sums <= 0))
    if bad.size:
        raise ValueError(f"Cannot normalize frames with nonpositive or nonfinite sums: {bad.tolist()}")
    if isinstance(target, str):
        if target == "mean":
            value = float(np.mean(sums))
        elif target == "median":
            value = float(np.median(sums))
        elif target == "first":
            value = float(sums[0])
        else:
            try:
                value = float(target)
            except ValueError as exc:
                raise ValueError("target must be mean, median, first, or a positive number") from exc
    else:
        value = float(target)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("Normalization target must be finite and positive")
    factors = value / sums
    normalized = np.empty(s.shape, dtype=np.float32)
    for i, factor in enumerate(factors):
        normalized[i] = s[i].astype(np.float64) * factor
    final_sums = np.sum(normalized, axis=(1, 2), dtype=np.float64)
    if (not np.isfinite(normalized).all() or
            not np.allclose(final_sums, value, rtol=1e-6, atol=0)):
        raise ValueError("Normalization cannot be represented accurately in float32")
    info = dict(target_sum=value, sums_before=sums, sums_after=final_sums,
                factors=factors)
    return (normalized, info) if return_info else normalized

def align_tomography_stack(stack, method="event_affine", translation_strategy="preserve_smooth",
                           events=None, smooth_spacing=35, lags=(1,2,4),
                           registration_sigma=1.4, scale_threshold=.015,
                           shear_threshold=.012,max_scale=.08,max_shear=.035,
                           max_shift=60., interpolation="linear", return_info=False,
                           normalize_sum=False, normalization_target="mean",
                           clip_nonnegative=False, check=None):
    """Align a (n_angles,ny,nx) stack with bounded, event-only affine changes.
    method: translation | event_affine | event_full_affine.
    Horizontal physical motion is preserved approximately with preserve_smooth;
    full removes all estimated horizontal motion (use as a diagnostic only).
    events: first index of each changed geometry; None detects automatically.
    Input must be finite. No angle list is assumed; frames must be in angular order.
    The first frame fixes the magnification/shear reference. Rotation center
    calibration is separate. Vertical translation is corrected in both strategies.
    interpolation: linear | cubic | spline5 (fifth-order SciPy B-spline).
    Registration itself always uses the existing linear interpolation.
    clip_nonnegative: optionally clip negative overshoot before normalization.
    normalize_sum: if True, equalize full-frame intensity sums AFTER alignment.
    normalization_target: mean | median | first | positive numeric sum.
    Default False preserves the original intensity handling. Frame-dependent
    normalization assumes constant total projected signal; use only when valid.
    check(), if given, is called for every frame; it may raise to stop.
    """
    stack=np.asarray(stack,dtype=np.float32)
    if stack.ndim!=3 or len(stack)<3 or not np.isfinite(stack).all():
        raise ValueError("Expected finite (n_angles,ny,nx), n_angles>=3")
    if smooth_spacing<5: raise ValueError("smooth_spacing must be >=5")
    _validate_interpolation(interpolation)
    _require_cv2()
    b=_prepare(stack,registration_sigma)
    if method=="translation":
        G=np.tile(np.eye(3),(len(stack),1,1));changes=[];pairs=None;isolated=[];unconfirmed=[]
        # Use supplied geometry event positions as translation step candidates.
        jump_events=[] if events is None else list(events)
    elif method in ("event_affine","event_full_affine"):
        G,changes,pairs,isolated,unconfirmed=_geometry(b,events,scale_threshold,shear_threshold,max_scale,max_shear,
                                 method=="event_full_affine",check)
        jump_events=[c["frame"] for c in changes]
    else: raise ValueError("unknown method")
    aligned,info=_align_with_geometry(stack,b,G,jump_events,translation_strategy,
                                      smooth_spacing,lags,max_shift,interpolation,check)
    info.update(method=method,translation_strategy=translation_strategy,
                events=changes,isolated_frames=isolated,unconfirmed_events=unconfirmed,pair_affines=pairs,geometry=G,
                interpolation=interpolation,clip_nonnegative=bool(clip_nonnegative))
    if clip_nonnegative:
        np.maximum(aligned,0,out=aligned)
    info["normalization"] = None
    if normalize_sum:
        aligned, info["normalization"] = normalize_frame_sums(
            aligned, target=normalization_target, return_info=True)
    return (aligned,info) if return_info else aligned

def sinogram_metrics(stack,coverage=None, sigma=1.0):
    """Angular first/second differences, normalized by spatial signal RMS.
    Same common coverage and fixed smoothing must be used for comparisons.
    Equal angular spacing assumed; no wrap-around. Lower angular residual
    is smoother, not proof of physically correct registration.
    """
    from scipy.ndimage import gaussian_filter, binary_erosion
    s=np.asarray(stack,dtype=np.float32)
    if coverage is None: coverage=np.ones(s.shape[1:],bool)
    coverage=binary_erosion(coverage,iterations=max(2,int(np.ceil(3*sigma))))
    if not coverage.any(): raise ValueError("empty common coverage")
    z=gaussian_filter(s,(0,sigma,sigma))
    scale=max(1e-12,float(np.sqrt(np.mean(z[:,coverage]**2))))
    d=np.diff(z,axis=0)[:,coverage]/scale
    d2=np.diff(z,n=2,axis=0)[:,coverage]/scale
    # High-frequency spatial detail relative to RMS, a blur diagnostic.
    hf=(s-z)[:,coverage]/scale
    return dict(angular_diff_rms=float(np.sqrt(np.mean(d*d))),
                angular_second_rms=float(np.sqrt(np.mean(d2*d2))),
                angular_diff_p95=float(np.percentile(np.sqrt(np.mean(d*d,axis=1)),95)),
                spatial_highpass_rms=float(np.sqrt(np.mean(hf*hf))),
                coverage_fraction=float(np.mean(coverage)))


def main():
    import argparse
    from pathlib import Path
    import tifffile
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",help="TIFF stack (angle,y,x)")
    parser.add_argument("--output",default=None)
    parser.add_argument("--method",default="event_affine",
                        choices=["translation","event_affine","event_full_affine"])
    parser.add_argument("--translation-strategy",default="preserve_smooth",
                        choices=["preserve_smooth","full"])
    parser.add_argument("--events",nargs="*",type=int,default=None,
                        help="first frame of each geometry change, zero-based; default automatic")
    parser.add_argument("--smooth-spacing",type=int,default=35)
    parser.add_argument("--scale-threshold",type=float,default=.015)
    parser.add_argument("--shear-threshold",type=float,default=.012)
    parser.add_argument("--registration-sigma",type=float,default=1.4)
    parser.add_argument("--interpolation", default="linear",
                        choices=["linear", "cubic", "spline5"],
                        help="final resampling method; spline5 reduces interpolation modulation")
    parser.add_argument("--clip-nonnegative", action="store_true",
                        help="clip negative interpolation overshoot before normalization")
    parser.add_argument("--normalize-sum",action="store_true",
                        help="equalize all final frame sums after alignment")
    parser.add_argument("--normalization-target",default="mean",
                        help="mean, median, first, or positive numeric sum")
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    _require_cv2()
    cv2.setNumThreads(args.threads)
    stack=tifffile.imread(args.input)
    aligned,info=align_tomography_stack(stack,method=args.method,
        translation_strategy=args.translation_strategy,events=args.events,
        smooth_spacing=args.smooth_spacing,scale_threshold=args.scale_threshold,
        shear_threshold=args.shear_threshold,registration_sigma=args.registration_sigma,
        return_info=True, normalize_sum=args.normalize_sum,
        normalization_target=args.normalization_target,
        interpolation=args.interpolation, clip_nonnegative=args.clip_nonnegative)
    p=Path(args.input)
    output=Path(args.output) if args.output else p.with_name(p.stem+"_aligned.tif")
    tifffile.imwrite(output,aligned,photometric="minisblack",compression="deflate",
                      metadata={"axes":"QYX"})
    np.save(output.with_suffix(".transforms.npy"),info["transforms"])
    print("Interpolation:",info["interpolation"])
    print("Detected geometry events:",info["events"])
    print("Before:",sinogram_metrics(stack,info["coverage"]))
    print("After:",sinogram_metrics(aligned,info["coverage"]))
    if info["normalization"] is not None:
        norm=info["normalization"]
        print("Normalization target:",norm["target_sum"])
        print("Frame sum range before:",norm["sums_before"].min(),norm["sums_before"].max())
        print("Frame sum range after:",norm["sums_after"].min(),norm["sums_after"].max())
        print("Normalization factor range:",norm["factors"].min(),norm["factors"].max())
    print("Saved",output)

if __name__=="__main__":
    main()
