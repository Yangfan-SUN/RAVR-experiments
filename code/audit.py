"""Independent finite-horizon trace-risk calculations for the two-dimensional oracle.

Both public functions return E[||estimate||^2] in original units, without dividing
by the Gaussian benchmark. They take all inputs explicitly and use no data files.
"""
import numpy as np


def ravr(n, L, b, z, x, K, T, tau, ms):
    """Propagate the mean and covariance through each individual SF update.

    H(v) equals diag(L,1)v + (0,b*u2) + batch_error plus the fresh term
    (0,z*sign*(v1-u1)). The state comprises five ordered pairs: deployment,
    sum of previous round outputs, batch error, inner query, sum of past queries.
    Each block restarts at its predecessor's averaged output. The SF average
    includes v_0 and excludes v_T.
    """
    ms = tuple(ms)
    if (not ms or min(ms) < 1 or K < 1 or T < 1 or
            n != K*sum(m+T for m in ms) or any(int(m) != m for m in ms)):
        raise ValueError("Inconsistent RAVR cost or batch sizes")
    eta = float(tau)/T
    # For |a|<=1, 0<=mean(a^t)<=1. Thus |u1|<=1.5 at every deployment.
    # Even if a<0, |a^t u1 -(1-a^t)1.5*mean(sign)|<=4.5<5.
    if not (0 < eta*L <= 2 and abs(x[0]) <= 1.5):
        raise ValueError("Fast-coordinate clipping inactivity is not certified")

    # Deterministic part of one inner step, with the same batch noise kept
    # throughout a deployment. The last pair receives the pre-update query.
    A = np.eye(10)
    A[6,6] -= eta*L
    A[7,7] -= eta
    A[7,1] -= eta*b
    A[6,4] = A[7,5] = -eta
    A[8,6] = A[9,7] = 1
    enter = np.zeros((10,4))
    enter[:4,:] = np.eye(4)
    enter[6:8,:2] = np.eye(2)
    leave = np.zeros((4,10))
    leave[:2,8:] = leave[2:,8:] = np.eye(2)/T
    leave[2:,2:4] = np.eye(2)
    G = np.array([[1.5*L,0.],[1.6,1.2]])
    base_cov = G@G.T
    mu = np.asarray(x,dtype=float)
    C = np.zeros((2,2))
    for m in ms:
        mu = np.pad(mu,(0,2))
        C = np.pad(C,((0,2),(0,2)))
        for _ in range(K):
            mu, C = enter@mu, enter@C@enter.T
            # The batch noise has zero conditional mean, so cross-covariances
            # with all previously measurable coordinates vanish.
            C[4:6,4:6] = base_cov/m
            C[5,5] += z*z*(mu[0]**2+C[0,0])/m
            for _ in range(T):
                # The new independent, centered sign adds variance only to v2.
                gap2 = (mu[6]-mu[0])**2 + C[6,6]+C[0,0]-2*C[6,0]
                mu, C = A@mu, A@C@A.T
                C[7,7] += (eta*z)**2*gap2
            mu, C = leave@mu, leave@C@leave.T
        mu, C = mu[2:]/K, C[2:,2:]/(K*K)
    return float(mu@mu + np.trace(C))


def sa(n, L, b, z, x, cap, c, nu, burn):
    """Evaluate the post-update average by a backward adjoint sweep.

    With t indexed from 1, the weight on innovation t in the output sum is
    1{t>burn}+(1-lambda*h_{t+1})*weight_{t+1}. Early innovations still affect
    the retained iterates. Innovation vectors are uncorrelated across times.
    Their coordinates need not be independent for the trace loss.
    """
    if not (n > burn >= 0 and L > 0 and cap > 0 and c > 0 and nu >= 0):
        raise ValueError("Invalid SA horizon, burn-in or gain")
    max_gain = min(float(cap), float(c)*L)
    # Invariance of [-5,5]: 5|1-g|+1.5g <= 5 at every fast gain g.
    if abs(x[0]) > 5 or max_gain > 10/6.5:
        raise ValueError("Fast-coordinate clipping inactivity is not certified")
    # Contiguous double buffers keep the memory cost at 16*n bytes.
    hs = np.arange(1,n+1,dtype=np.float64)
    np.power(hs,-float(nu),out=hs)
    hs *= c
    np.minimum(hs,cap/L,out=hs)
    hs = memoryview(hs)
    prev = memoryview(np.empty(n,dtype=np.float64))
    second = float(x[0])**2
    for i,h in enumerate(hs):
        prev[i] = second
        gain = L*h
        second = (1-gain)**2*second + (1.5*gain)**2
    uf = us = vf = vs = 0.
    for i in range(n-1,-1,-1):
        h = hs[i]
        if i >= burn:
            uf += 1
            us += 1
        vf += (uf*h*L*1.5)**2
        vs += (us*h)**2*(1.6**2+1.2**2+z*z*prev[i])
        uf *= 1-L*h
        us *= 1-(1+b)*h
    bias2 = (uf*x[0])**2 + (us*x[1])**2
    return float((bias2+vf+vs)/(n-burn)**2)
