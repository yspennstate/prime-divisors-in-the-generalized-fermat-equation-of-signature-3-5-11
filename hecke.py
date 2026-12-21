"""Exact Hecke computations over Q(sqrt(5)). Run with Python 3."""
from itertools import product
from collections import Counter

from math import isqrt, prod

def representatives(p):
    conj=p<0
    p=abs(p)
    a,b={19:(4,1),41:(6,1)}[p]
    goal=(a+b,-b) if conj else (a,b)
    root=-goal[0]*pow(goal[1],-1,p)%p
    assert (root**2-root-1)%p==0
    u,v=next((u,v) for u in range(p) for v in range(p) if (u*u+v*v+1)%p==0)
    def kernel(q):
        # Take a nonzero row modulo p, normalize projectively
        w,x,y,z=q
        W,X,Y,Z=[(a+root*b)%p for a,b in q]
        A,B=(W+u*Y+v*Z)%p,(X+v*Y-u*Z)%p
        C,D=(-X+v*Y-u*Z)%p,(W-u*Y-v*Z)%p
        assert (A*D-B*C)%p==0
        if A==B==0: A,B=C,D
        assert A or B
        return None if not B else A*pow(B,-1,p)%p
    R=2*isqrt(p)+2
    coords=[(a,b) for a,b in product(range(-R,R+1),repeat=2) if 2*a*a+2*a*b+3*b*b<=2*goal[0]+goal[1]]
    pairs={}
    for x,y in product(coords,repeat=2):
        t=sum(a*a+b*b for a,b in (x,y))
        r=sum(2*a*b+b*b for a,b in (x,y))
        pairs.setdefault((t,r),[]).append((x,y))
    reps={}
    for (t,r),X in pairs.items():
        for A,B in product(X,pairs.get((goal[0]-t,goal[1]-r),())):
            reps[kernel(A+B)]=A+B
    assert len(reps)==p+1,(len(reps),p)
    return list(reps.values())

def local(p, e, reps=()):
    # a + b*phi modulo p^e for p=3, or modulo sqrt(5)^e for p=5
    n = 3**e if p == 3 else 5**((e+1)//2)
    m = n//5 if p == 5 and e%2 else n
    def red(a, b=0):
        return ((a+3*(b-b%m))%n,b%m)
    zero, one, phi = red(0), red(1), red(0,1)
    def add(*xs):
        return red(sum(x[0] for x in xs),sum(x[1] for x in xs))
    def mul(x,y):
        a,b=x
        c,d=y
        return red(a*c+b*d,a*d+b*c+b*d)
    ring = list(product(range(n),range(m)))
    inv = {}
    for u in ring:
        a,b=u
        d=(a*a+a*b-b*b)%n
        if d%p:
            v=pow(d,-1,n)
            inv[u]=red(v*(a+b),-v*b)
            assert mul(u,inv[u]) == one
    lines = [(x,one) for x in ring]+[(one,x) for x in ring if x not in inv]
    def action(g):
        a,b,c,d=g
        def act(pair):
            x,y=pair
            u=add(mul(a,x),mul(b,y))
            v=add(mul(c,x),mul(d,y))
            return (mul(u,inv[v]),one) if v in inv else (one,mul(v,inv[u]))
        perm = dict(zip(lines,map(act,lines)))
        assert set(perm.values())==set(lines)
        return perm
    a,b=(1,5) if p==3 else (7,0)
    assert (a*a+b*b+1)%n==0
    def quat(w,x,y,z):
        # w + xi + yj + zk in Hamilton coordinates
        A,B,C,D=mul(red(a),y),mul(red(b),y),mul(red(b),z),mul(red(-a),z)
        neg=red(-1)
        return (add(w,A,C),add(x,B,D),add(mul(neg,x),B,D),
                add(w,mul(neg,add(A,C))))
    # scalar multiples by 2 give the same action
    return lines, [action(quat(*q)) for q in [
        (zero,one,zero,zero), (one,one,one,one), (zero,one,phi,red(-1,1)),
        (one,one,zero,zero)]] + [action(quat(*(red(*c) for c in q))) for q in reps]

def hecke(i,j,prime=2):
    reps=[] if prime==2 else representatives(prime)
    L,g=local(3,i,reps)
    M,h=local(5,j,reps)
    def apply(k,x):
        return (g[k][x[0]],h[k][x[1]])
    orbits=[]
    index={}
    for x in product(L,M):
        if x in index:
            continue
        index[x]=len(orbits)
        orbit=[x]
        for y in orbit:
            for k in range(3):
                w=apply(k,y)
                if w not in index:
                    index[w]=len(orbits)
                    orbit.append(w)
        assert 60%len(orbit)==0
        orbits.append(orbit)
    T=[]
    for orbit in orbits:
        if reps:
            C=Counter(index[apply(4+t,orbit[0])] for t in range(len(reps)))
            T.append([C[k] for k in range(len(orbits))])
            continue
        C=Counter(index[apply(3,x)] for x in orbit)
        assert all(5*c%len(orbit)==0 for c in C.values())
        T.append([5*C[k]//len(orbit) for k in range(len(orbits))])
    return T,[len(o) for o in orbits]

def counts(p, required=None):
    d=next(i for i in range(2,p) if pow(i,(p-1)//2,p)==p-1)
    chi=[(0 if i==0 else 1 if pow(i,(p-1)//2,p)==1 else -1) for i in range(p)]
    def mul(x,y):
        a,b=x
        c,e=y
        return ((a*c+b*e*d)%p,(a*e+b*c)%p)
    points=[]
    for t in product(range(p), repeat=2):
        u=mul(mul(t,t),t)
        points.append((*t,*u,*mul(u,u)))
    seen=set()
    for x,y in product(range(p),repeat=2):
        if (x**3+y**5)%p==0 or (x,y) in seen: continue
        seen.update((x*pow(k,5,p)%p,y*pow(k,3,p)%p) for k in range(1,p))
        if required is not None:
            A=-1-sum(chi[(a**6+10*y*a**3+12*x*a+5*y*y)%p] for a in range(p))
            if (A-required)%11: continue
        A=Z=-1
        for a,b,c,e,g,h in points:
            r=(g+10*y*c+12*x*a+5*y*y)%p
            s=(h+10*y*e+12*x*b)%p
            Z-=chi[(r*r-d*s*s)%p]
            if not b: A-=chi[r]
        assert (A*A-Z)%2==0
        B=(A*A-Z)//2
        yield A,B

def frey(p):
    pairs=set()
    for A,B in counts(p):
        for a in range(11):
            if (a*a-A*a+B-2*p)%11==0:
                pairs.add((a,(A-a)%11))
    return pairs

def eig(T,V,k):
    # V contains basis vectors as rows
    pivots={}
    ans=[]
    for v in V:
        w=[(sum(a*b for a,b in zip(r,v))-k*c)%11 for r,c in zip(T,v)]
        for i in range(len(v)):
            if not w[i]:continue
            if i not in pivots:
                s=pow(w[i],-1,11)
                pivots[i]=([x*s%11 for x in w],[x*s%11 for x in v])
                break
            a,b=pivots[i]
            v=[(x-w[i]*y)%11 for x,y in zip(v,b)]
            w=[(x-w[i]*y)%11 for x,y in zip(w,a)]
        else:
            ans.append(v)
    return ans

def forced(p):
    if p==11:
        return all((122+12*A+B)%121 or (4+14*A+2*B)%11 for A,B in counts(p))
    if p%5 in [2,3]:
        return all((A*A-2*B+2*(p*p+1))%11 for A,B in counts(p))
    s=(1 if p%5==1 else -1)*(1 if p%3==1 else -1)
    a=s*(1+p)
    return all((A-2*a)%11 or (B-2*p-a*a)%11 for A,B in counts(p,2*a))

def compare(i,j,p):
    T,sizes=hecke(i,j)
    U,_=hecke(i,j,p)
    W,_=hecke(i,j,-p)
    n=len(T)
    V=[[int(k==l) for k in range(n)] for l in range(n)]
    # The vector of orbit sizes is a left eigenvector with eigenvalue 5.
    assert all(sum(a*row[k] for a,row in zip(sizes,T))==5*sizes[k]
               for k in range(n))
    assert sum(sizes)%11 and all(sum(row)==5 for row in T)
    assert len(eig(T,V,5))==1 and not eig(T,V,-5)
    good=frey(p)
    bad={(a*(p+1)%11,b*(p+1)%11) for a,b in product([1,-1],repeat=2)}
    print("level",i,j,"dimension",n,"good pairs",len(good))
    for k in [0,-1 if i==1 else 1]:
        X=eig(T,V,k)
        table={}
        # The quadratic twist has value -1 at both primes over p.
        for a in range(11):
            Y=eig(U,X,-a)
            for b in range(11):
                Z=eig(W,Y,-b)
                if Z:
                    table[a,b]=len(Z)
        print("T2",k,"dimension",len(X),"pairs and dimensions",table)
        assert not set(table).intersection(good|bad)

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without optimization")
    compare(1,3,41)
    compare(3,1,19)
    primes=[7,11,13,19,23,29,31,41,59,61,79,101,139]
    for p in primes:
        assert all(p%j for j in range(2,isqrt(p)+1))
        assert forced(p),p
    print("Product including 2, 3, 5",30*prod(primes))
