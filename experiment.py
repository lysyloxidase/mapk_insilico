"""Synthetic MAPK observability benchmark, based on BIOMD0000000010.
All perturbation protocols, noise and parameter distributions are hypothetical.
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
SCALE = np.array([100.,300.,300.,300.,300.])
NOM = np.array([2.5,.25,.025,.025,.75,.75,.025,.025,.5,.5])
TIMES = [600,700,800,900,1000]

# State order: MKKK-P, MKK-P, MKK-PP, MAPK-P, MAPK-PP.
def rhs(x, p, u, inh, feedback):
    a,b,c,d,e = x.T
    aa=100-a; bb=300-b-c; dd=300-d-e
    v1=p[:,0]*u*aa/(10+aa)/(1+feedback*e/9)
    v2=p[:,1]*a/(8+a)
    v3=p[:,2]*a*bb/(15+bb); v4=p[:,3]*a*b/(15+b)
    v5=p[:,4]*c/(15+c); v6=p[:,5]*b/(15+b)
    v7=p[:,6]*inh*c*dd/(15+dd); v8=p[:,7]*inh*c*d/(15+d)
    v9=p[:,8]*e/(15+e); v10=p[:,9]*d/(15+d)
    return np.column_stack((v1-v2,v3-v4+v5-v6,v4-v5,v7-v8+v9-v10,v8-v9))

def check(x):
    if not np.isfinite(x).all() or min(x.min(),(100-x[:,0]).min(),(300-x[:,1]-x[:,2]).min(),(300-x[:,3]-x[:,4]).min()) < -1e-6:
        raise ValueError('Mass or non-negativity constraint violated')

def advance(x,p,u,inh,fb,seconds,dt):
    steps=round(seconds/dt)
    if abs(steps*dt-seconds)>1e-9: raise ValueError('dt must divide segment duration')
    for _ in range(steps):
        k1=rhs(x,p,u,inh,fb); k2=rhs(x+dt*k1/2,p,u,inh,fb)
        k3=rhs(x+dt*k2/2,p,u,inh,fb); k4=rhs(x+dt*k3,p,u,inh,fb)
        x=x+dt*(k1+2*k2+2*k3+k4)/6
    check(x)
    return x

def sample(n,rng,ood=False,hetero=.15):
    a=rng.beta(2,5,n)*100
    b=rng.dirichlet([5,2,2],n)*300; d=rng.dirichlet([5,2,2],n)*300
    x=np.column_stack([a,b[:,1:],d[:,1:]])
    p=NOM*np.exp(rng.normal(0,hetero,(n,10)))
    u=rng.uniform(.5,1.5,(n,5))
    if ood:
        sign=rng.choice([-1,1],n); u[:,:4]=1+sign[:,None]*np.array([.48,-.48,.48,-.48])
    inh=rng.uniform(.35,1,n) # known future rate multiplier, not a drug dose
    return x,p,u,inh

def simulate_before_intervention(sample, fb, dt=2):
    x,p,u,_=sample; x=x.copy(); ones=np.ones(len(x)); obs=[]
    for k in range(4):
        for half in range(2):
            x=advance(x,p,u[:,k],ones,fb,100,dt)
            if k*200+(half+1)*100 in TIMES: obs.append(x.copy())
    return np.stack(obs, axis=1)

def simulate_after_intervention(x, p, u, inh, fb, dt=2):
    obs=[]
    for _ in range(2):
        x=advance(x,p,u,inh,fb,100,dt); obs.append(x.copy())
    return np.stack(obs, axis=1)

def simulate(sample,fb,dt=2):
    _,p,u,inh=sample
    before=simulate_before_intervention(sample,fb,dt)
    after=simulate_after_intervention(before[:,-1,:],p,u[:,4],inh,fb,dt)
    return np.concatenate((before,after),axis=1)/SCALE

def numerical_check(dt):
    sample0=sample(16,np.random.default_rng(42))
    a=simulate(sample0,1,dt); b=simulate(sample0,1,dt/2)
    x0=np.array([[10.,10.,10.,10.,10.]])
    p=NOM[None,:]; u=np.ones(1)
    ref=solve_ivp(lambda t,x:rhs(x[None,:],p,u,u,1)[0],(0,1000),x0[0],rtol=1e-10,atol=1e-10,t_eval=[1000],method='DOP853')
    v=advance(x0,p,u,u,1,1000,dt)
    err=float(np.max(np.abs(a-b))); referr=float(np.max(np.abs(v[0]-ref.y[:,-1])/SCALE))
    assert ref.success and max(err,referr)<1e-3, (err,referr)
    return {'step_halving_max_fraction_error':err,'adaptive_solver_max_fraction_error':referr}

def features(obs,context,rep):
    x=obs[:,2,:]; y=x[:,4:5]
    return {'current':np.c_[context,y], 'history3':np.c_[context,obs[:,:3,4]],
            'panel3':np.c_[context,x[:,[0,2,4]]], 'repeat3':np.c_[context,y,rep],
            'full_state':np.c_[context,x]}

def bootdiff(a,b,rng):
    d=a-b; n=len(d); v=np.mean(d[rng.integers(n,size=(1000,n))],axis=1)
    return float(d.mean()),*map(float,np.quantile(v,[.025,.975]))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--train',type=int,default=2000);ap.add_argument('--test',type=int,default=600);ap.add_argument('--seeds',type=int,default=3);ap.add_argument('--jobs',type=int,default=2);ap.add_argument('--dt',type=float,default=2);ap.add_argument('--out',default='results');ap.add_argument('--trees',type=int,default=100);ap.add_argument('--feedback',type=float,nargs='+',default=[0.,1.]);ap.add_argument('--noise',type=float,nargs='+',default=[0.,.03,.08]);ap.add_argument('--heterogeneity',type=float,default=.15);ap.add_argument('--seed-start',type=int,default=0);args=ap.parse_args()
    if min(args.train,args.test,args.seeds,args.trees,args.jobs)<1 or args.dt<=0 or args.heterogeneity<0 or min(args.feedback)<0 or min(args.noise)<0 or args.seed_start<0: ap.error('Invalid non-positive size, dt, or negative scenario parameter')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);start=time.time();checks=numerical_check(args.dt); print('Numerical checks:',checks,flush=True)
    records=[]; pairs=[]; oracles=[]; example=None
    for seed in range(args.seed_start,args.seed_start+args.seeds):
      rng=np.random.default_rng(1000+seed)
      tr=sample(args.train,rng,hetero=args.heterogeneity); te=sample(args.test,rng,hetero=args.heterogeneity); oo=sample(args.test,rng,ood=True,hetero=args.heterogeneity)
      data={'train':tr,'IID':te,'OOD':oo}
      for fb in args.feedback:
        sim={k:simulate(s,fb,args.dt) for k,s in data.items()}
        if fb==1 and seed==0: example=sim['IID'][0].tolist()
        for split in ['IID','OOD']:
          _,p,u,inh=data[split]; true=sim[split][:,2,:]*SCALE
          for label,par in [('exact_parameters',p),('nominal_parameters',np.broadcast_to(NOM,p.shape))]:
            x=true.copy()
            for h in range(2):
              x=advance(x,par,u[:,4],inh,fb,100,args.dt)
              err=(x[:,4]/300-sim[split][:,3+h,4])**2
              oracles.append(dict(seed=seed,feedback=fb,split=split,horizon_s=100*(h+1),oracle=label,rmse=float(np.sqrt(err.mean())),mse=float(err.mean()),target_sd=float(sim[split][:,3+h,4].std()),target_mean=float(sim[split][:,3+h,4].mean())))
        for noise in args.noise:
          rng_noise=np.random.default_rng(90000+seed*100+int(round(fb*10))+int(round(noise*100)))
          rng_boot=np.random.default_rng(80000+seed*100+int(round(fb*10))+int(round(noise*100)))
          ob={k:v+rng_noise.normal(0,noise,v.shape) for k,v in sim.items()}
          feats={k:features(ob[k],np.c_[data[k][2],data[k][3]],sim[k][:,2,4:5]+rng_noise.normal(0,noise,(len(sim[k]),2))) for k in sim}
          y=sim['train'][:,3:,4]; base=ob['train'][:,2,4:5]
          for kind in ['ridge','trees']:
            preds={k:{} for k in ['IID','OOD']}
            for name,X in feats['train'].items():
              model=make_pipeline(StandardScaler(),Ridge(alpha=10)) if kind=='ridge' else ExtraTreesRegressor(n_estimators=args.trees,min_samples_leaf=5,max_features=1.,random_state=seed,n_jobs=args.jobs)
              model.fit(X,y-base)
              for split in preds: preds[split][name]=ob[split][:,2,4:5]+model.predict(feats[split][name])
            for split,pp in preds.items():
              target=sim[split][:,3:,4]; cur=ob[split][:,2,4:5]; pp['persistence']=np.repeat(cur,2,axis=1); pp['train_mean']=np.broadcast_to(y.mean(axis=0),target.shape)
              pp['linear_trend']=cur+(cur-ob[split][:,1,4:5])*np.array([1.,2.])
              for h in range(2):
                errors={k:(np.clip(v[:,h],0,1)-target[:,h])**2 for k,v in pp.items()}
                for name,err in errors.items():
                  records.append(dict(seed=seed,feedback=fb,noise=noise,split=split,horizon_s=100*(h+1),model=kind,features=name,rmse=float(np.sqrt(err.mean())),mse=float(err.mean()),n=len(err)))
                for a,b in [('current','history3'),('panel3','history3'),('repeat3','history3')]:
                  diff,lo,hi=bootdiff(errors[a],errors[b],rng_boot)
                  pairs.append(dict(seed=seed,feedback=fb,noise=noise,split=split,horizon_s=100*(h+1),model=kind,reference=a,alternative=b,mse_gain=diff,lo=lo,hi=hi))
        print(f'seed={seed} feedback={fb} finished',flush=True)
    for name,rows in [('scores.csv',records),('paired_bootstrap.csv',pairs),('oracle.csv',oracles)]:
      with open(out/name,'w',newline='') as f: w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    meta={'args':vars(args),'checks':checks,'wall_seconds':time.time()-start,'example_times_s':TIMES,'example_feedback_trajectory':example,'note':'Synthetic, not experimental or clinical data. Bootstrap conditional on fitted model and simulator.'}
    (out/'run.json').write_text(json.dumps(meta,indent=2)); print(json.dumps(meta,indent=2))

if __name__=='__main__':main()
