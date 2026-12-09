"""Bin-by-bin c3(x) at the two reference states, anchored (z = 0 cavity potential) and weighted, out to 45 A: the far-field tail
gamma that, with the exclusion term, accounts for the far-field odd residual (far_field_odd.py). Run from pilot/ after S4_analyse.py."""
import io, contextlib
src=open("S4_frumkin.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(src)
for key,(zo,zr) in ((("6.6","0.1","0.1"),(3,2)),(("8.4","0.1","0.1"),(3,4))):
    d,s,c=key; dt=float(d); xr=dt/2; neup,spec=spec_for(d,s,c); dx=0.25; xg=np.arange(xr+dx/2,45,dx)
    per={}
    for item in spec.split(";"):
        zs_,pres=item.split(":"); zt=float(zs_)
        if zt<0.5: continue
        for p in pres.split(","):
            for f in sorted(glob.glob(f"r2/{p}_{s}_{c}_{zs_}_{dt}_*.npz")):
                r=np.load(f); a_,b_,q,z,W,H=run_stats(r,dt)
                if q<1: continue
                ok=np.isfinite(W)
                per.setdefault(abs(zt),[]).append((np.interp(xg,z[ok],W[ok])-np.interp(H-xg,z[ok],W[ok]))/2/zt)
    # anchor profile
    A=[]
    for p in neup.split(","):
        for f in sorted(glob.glob(f"r2/{p}_{s}_{c}_0_{dt}_*.npz")):
            r=np.load(f); a_,b_,q,*_=run_stats(r,dt)
            if q<1: continue
            H=float(r["H"]); pm=r["pm"]; n=pm[:,0]
            with np.errstate(invalid="ignore",divide="ignore"): m=pm[:,1]/n
            nbt=n.size; zc=(np.arange(nbt)+0.5)*H/nbt
            msym=(m-m[::-1])/2
            ok=np.isfinite(msym)
            A.append(np.interp(xg,zc[ok],msym[ok]))
    A=np.array(A)
    zz=sorted(per); Y=[np.nanmean(np.array(per[k]),0) for k in zz]; E=[np.nanstd(np.array(per[k]),0,ddof=1)/np.sqrt(len(per[k])) for k in zz]
    Y=[np.nanmean(A,0)]+Y; E=[np.nanstd(A,0,ddof=1)/np.sqrt(len(A))]+E; zz=[0.0]+zz
    Y=np.array(Y); E=np.array(E); X=np.array(zz)**2
    c3a=[]; c3u=[]
    for j in range(len(xg)):
        y=Y[:,j]; e=E[:,j]
        b,C=wlsC(X,y,e); c3a.append(-b[1])
        bu=np.linalg.lstsq(np.vstack([np.ones(len(X)-1),-X[1:]]).T,y[1:],rcond=None)[0]; c3u.append(bu[1])
    c3a=np.array(c3a); c3u=np.array(c3u)
    near=xg<xr+WIN
    sm=lambda v: np.convolve(v,np.ones(5)/5,mode="same")
    for lab,v in (("anchored weighted",c3a),("unweighted unanch",c3u)):
        print(key,lab, "x1=%.1f: "%(3*3.04/np.sqrt(0.1)), np.round([np.mean(v[(xg>xr+a)&(xg<xr+a+3)]) for a in (12,18,24,27,30,33)],5), "contact %.4f | 1-2A %.4f | 3-4A %.4f | 6-8A %.4f | 10-12A %.4f"%(np.mean(v[near]),np.mean(v[(xg>xr+1)&(xg<xr+2)]),np.mean(v[(xg>xr+3)&(xg<xr+4)]),np.mean(v[(xg>xr+6)&(xg<xr+8)]),np.mean(v[(xg>xr+10)&(xg<xr+12)])))

