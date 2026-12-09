"""Far-field odd residual explained (referee panel round 2, R1): the null W = z psi misses the exclusion term. Compares the odd
far-field residual at each |z| with z*(phi_cav - psi) measured in the z = 0 runs; the remainder is the c3(x) tail (see c3_profile_tail.py).
Run from pilot/ with the edlmc venv after S4_analyse.py."""
import io, contextlib
src=open("S4_frumkin.py").read()
with contextlib.redirect_stdout(io.StringIO()): exec(src)
# far-field: cavity-minus-psi (z=0 runs) at the ff positions, vs odd residual per z
rows=[]
for key in CLAIM:
    d,s,c=key; dt=float(d); xr=dt/2; neup,spec=spec_for(d,s,c)
    eps=[]; 
    for p in neup.split(","):
        for f in sorted(glob.glob(f"r2/{p}_{s}_{c}_0_{dt}_*.npz")):
            r=np.load(f); a_,b_,q,z,W,H=run_stats(r,dt)
            if q<1: continue
            cm=float(r["cmid"]); x1=min(max(3*3.04/np.sqrt(cm),12.0),H/2-dt-xr)
            pm=r["pm"]; n=pm[:,0]
            with np.errstate(invalid="ignore",divide="ignore"): m=pm[:,1]/n
            nbt=n.size; zc=(np.arange(nbt)+0.5)*H/nbt; zs=r["zs"]; psi=r["psi"]
            e=[]
            for x in (x1, min(1.3*x1,H/2-dt-xr)):
                xx=xr+x; sel=np.abs(zc-xx)<1.5; selb=np.abs(zc-(H-xx))<1.5
                cav=(np.nanmean(m[sel])-np.nanmean(m[selb]))/2
                ps=(np.interp(xx,zs,psi)-np.interp(H-xx,zs,psi))/2
                e.append(cav-ps)
            eps.append(e)
    eps=np.array(eps); 
    res={}
    for k,A in S[key]["ff"].items():
        if len(A)<2: continue
        o=(A[:,[0,2]]-A[:,[1,3]])/2; res[k]=(o.mean(0),o.std(0,ddof=1)/np.sqrt(len(o)))
    rows.append((key,eps.mean(0),eps.std(0,ddof=1)/np.sqrt(len(eps)),res))
E1=np.array([r[1][0] for r in rows]); print("cavity - psi at x1 (odd, per unit z): median %.4f, weighted-ish mean %.4f, range %.4f..%.4f"%(np.median(E1),E1.mean(),E1.min(),E1.max()))
for k in (1.0,3.0,4.0):
    v=np.array([r[3][k][0][0] for r in rows if k in r[3]]); se=np.array([r[3][k][1][0] for r in rows if k in r[3]]); ep=np.array([r[1][0] for r in rows if k in r[3]])
    w=1/se**2
    print(f"|z|={k}: odd resid wmean {np.sum(v*w)/np.sum(w):+.4f}; predicted z*eps wmean {np.sum(k*ep*w)/np.sum(w):+.4f}; resid - z*eps {np.sum((v-k*ep)*w)/np.sum(w):+.4f} ± {np.sqrt(1/np.sum(w)):.4f}")
