"""Unified projected model, Eq. (22) and projected Eq. (4).
Units: adjacent normal-level spacing Lambda=1. Odd uniform LM=21 fixes h/g.
All spectra are BdG eigenenergies, no numerical derivative needed for J1.
"""
import numpy as np
import json

LM=21
q0=(LM+1)//2
ratio=np.cos(np.pi/(LM+1))
theta=np.arange(2048)*2*np.pi/2048
ct=np.cos(theta)
sx=np.array([[0,1],[1,0]],complex)
sy=np.array([[0,-1j],[1j,0]],complex)

def single(mu,g,three=True,th=theta):
    th=np.atleast_1d(th)
    eps=np.array([mu+1,mu,mu-1]) if three else np.array([mu])
    amps=np.array([ratio*g,g,ratio*g]) if three else np.array([g])
    signs=np.array([-1,1,-1]) if three else np.array([1])
    D=2+2*len(eps)
    A=np.zeros((len(th),D,D))
    for k,(e,a,p) in enumerate(zip(eps,amps,signs)):
        ia,ib=2+2*k,3+2*k
        A[:,ia,ib]=-e
        A[:,0,ib]=-a
        A[:,1,ia]=p*a*np.cos(th/2)
        A[:,1,ib]=-p*a*np.sin(th/2)
    return 1j*(A-A.transpose(0,2,1))

def positive(H):
    return np.linalg.eigvalsh(H)[:,H.shape[-1]//2:]

def first(E):
    return -2*np.mean((E-E[0])*ct[:,None],axis=0) if E.ndim==2 else -2*np.mean((E-E[0])*ct)

def ladder(mu,g,r,phi,three=True):
    H=single(mu,g,three)
    D=H.shape[-1]
    T=np.zeros((D,D),complex)
    for i in range(2,D,2):
        T[i,i+1]=1j;T[i+1,i]=-1j
    V=-r*(np.cos(phi/2)*np.kron(sx,T)+np.sin(phi/2)*np.kron(sy,np.eye(D)))
    HH=np.stack([np.kron(np.eye(2),h) for h in H])+V
    e=positive(HH)
    E=-.5*e.sum(axis=1)
    return E,float(e.min())

def schur_det_check(mu,g):
    th=np.array([.2,1.1,2.7,4.2])
    H=single(mu,g,True,th)
    eps=np.array([mu+1,mu,mu-1])
    a=np.array([ratio*g,g,ratio*g])
    p=np.array([-1,1,-1])
    errs=[]
    for i,t in enumerate(th):
        for z in [.13+.17j,.8+.2j,1.2+.5j]:
            den=z*z-eps*eps
            A=np.sum(a*a*z/den)
            B=np.sum(p*a*a*z/den)
            C=np.sum(p*a*a*eps/den)
            pred=np.prod(den)*((z-A)**2-B**2*np.sin(t/2)**2-C**2*np.cos(t/2)**2)
            direct=np.linalg.det(z*np.eye(8)-H[i])
            errs.append(abs(pred-direct)/max(abs(direct),1e-15))
    return max(errs)

def scan():
    g=.04;r=.064
    rows=[]
    for mu in np.linspace(-.25,.25,101):
        e=positive(single(mu,g))
        En=-np.maximum(e,r)
        J=first(En)
        Eg=En.sum(axis=1)
        e0=positive(single(mu,g,False))
        Jone=first(-np.maximum(e0,r)).sum()
        # actual phase minimum on grid and energy pi minus zero
        i=int(np.argmin(Eg))
        rows.append(dict(mu=float(mu),e_max=e.max(axis=0).tolist(),e_min=e.min(axis=0).tolist(),
                         J_n=J.tolist(),J_total=float(J.sum()),J_one=float(Jone),
                         phase_min_over_pi=float(theta[i]/np.pi),delta_E_pi=float(Eg[len(theta)//2]-Eg[0])))
    return rows

def checks():
    res=[]
    for g in [.04,.02,.01,.005]:
        r=1.6*g
        e=positive(single(0,g))
        J=first(-np.maximum(e,r))
        h=ratio*g
        pred=(2*g*g*h*h+h**4)/2
        res.append(dict(g=g,r=r,J=float(J.sum()),prediction=pred,rel=float(J.sum()/pred-1),
                        low_cancel=bool(e[:,1].max()<r<e[:,2].min())))
    off=[]
    for mu in [.2,.1,.05,.025]:
        g=.08*mu;r=.5*mu
        e=positive(single(mu,g))
        J=first(-np.maximum(e,r))
        pred=-g**4/(4*mu**3)
        off.append(dict(mu=mu,g=g,r=r,J2=float(J[1]),Jhi=float(J[2:].sum()),Jtotal=float(J.sum()),prediction=pred,relative=float(J.sum()/pred-1),
                        window=bool(e[:,0].max()<r<e[:,1].min())))
    return res,off

def phi_scan():
    rows=[]
    for r in [.08,.04,.02]:
        g=.06*r
        for f in [1/3, .5, 2/3,.8,.9,.95,.98,.99,1.]:
            phi=f*np.pi;s=np.sin(phi/2);mu=r*(s-1)
            E,gap=ladder(mu,g,r,phi,True)
            Eone,gapone=ladder(mu,g,r,phi,False)
            j=float(first(E));jo=float(first(Eone))
            pred=g**4*(1-s*s)*(1+3*s)/(64*r**3*s**3)
            residual=(2*g*g*(ratio*g)**2+(ratio*g)**4)/2
            rows.append(dict(r=r,g=g,phi_over_pi=f,mu=mu,J_three=j,J_one=jo,pred=pred,residual_pi=residual,
                             gap=gap,gap_one=gapone,phase_min_over_pi=float(theta[np.argmin(E)]/np.pi)))
    return rows

if __name__=='__main__':
    rows=scan()
    res,off=checks()
    phi=phi_scan()
    E,_=ladder(.1,.04,.064,np.pi)
    exact=-np.maximum(positive(single(.1,.04)),.064).sum(axis=1)
    out=dict(LM=LM,ratio=ratio,schur_error=max(schur_det_check(m,.04) for m in [0,.02,.1,.2]),
             phi_pi_identity_error=float(np.max(abs(E-exact))),scan=rows,resonance=res,off=off,phi=phi)
    print(json.dumps(out))
