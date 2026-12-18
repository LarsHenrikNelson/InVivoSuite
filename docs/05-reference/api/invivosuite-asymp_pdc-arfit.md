# `invivosuite.asymp_pdc.arfit`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/asymp_pdc/arfit.py)

## Functions

### `arfit`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/asymp_pdc/arfit.py#L5)

```python
arfit(v, pmin, pmax, selector=None, no_const=None)
```

ARFIT       Stepwise least squares estimation of multivariate AR model.

[w,A,C,SBC,FPE,th]=ARFIT(v,pmin,pmax) produces estimates of the
parameters of a multivariate AR model of order p,

    v(k,:)' = w' + A1*v(k-1,:)' +...+ Ap*v(k-p,:)' + noise(C),

where p lies between pmin and pmax and is chosen as the optimizer
of Schwarz's Bayesian Criterion. The input matrix v must contain
the time series data, with columns of v representing variables
and rows of v representing observations.  ARFIT returns least
squares estimates of the intercept vector w, of the coefficient
matrices A1,...,Ap (as A=[A1 ... Ap]), and of the noise covariance
matrix C.

As order selection criteria, ARFIT computes approximations to
Schwarz's Bayesian Criterion and to the logarithm of Akaike's Final
Prediction Error. The order selection criteria for models of order
pmin:pmax are returned as the vectors SBC and FPE.

The matrix th contains information needed for the computation of
confidence intervals. ARMODE and ARCONF require th as input
arguments.

If the optional argument SELECTOR is included in the function call,
as in ARFIT(v,pmin,pmax,SELECTOR), SELECTOR is used as the order
selection criterion in determining the optimum model order. The
three letter string SELECTOR must have one of the two values 'sbc'
or 'fpe'. (By default, Schwarz's criterion SBC is used.) If the
bounds pmin and pmax coincide, the order of the estimated model
is p=pmin=pmax.

If the function call contains the optional argument 'zero' as the
fourth or fifth argument, a model of the form

       v(k,:)' = A1*v(k-1,:)' +...+ Ap*v(k-p,:)' + noise(C)

is fitted to the time series data. That is, the intercept vector w
is taken to be zero, which amounts to assuming that the AR(p)
process has zero mean.

Modified 29-Dec-00
Author: Tapio Schneider
        tapio@gps.caltech.edu

**Parameters:**

- **v** (`np.array`) — nChan x npoints
- **pmin** (`int`) — _description_
- **pmax** (`int`) — _description_
- **selector** (`string`, default: `None`) — Schwarz's Bayesian Criterion (sbc) or
- **no_const** (`string`, default: `None`) — _description_. Defaults to None.

**Raises:**

- `ValueError` — _description_
- `ValueError` — _description_
- `ValueError` — _description_
- `ValueError` — _description_

**Returns:**

- **_type_** — _description_

### `arqr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/asymp_pdc/arfit.py#L154)

```python
arqr(v, p, mcor)
```

ARQR        QR factorization for least squares estimation of AR model.

R, SCALE =ARQR(v,p,mcor) computes the QR factorization needed in
the least squares estimation of parameters of an AR(p) model. If
the input flag mcor equals one, a vector of intercept terms is
being fitted. If mcor equals zero, the process v is assumed to have
mean zero. The output argument R is the upper triangular matrix
appearing in the QR factorization of the AR model, and SCALE is a
vector of scaling factors used to regularize the QR factorization.

ARQR is called by ARFIT.

See also ARFIT.

Modified 29-Dec-99
Author: Tapio Schneider
        tapio@gps.caltech.edu

**Parameters:**

- **v** (`np.array`) — nChans x nTimepoints
- **p** (`_type_`) — _description_
- **mcor** (`_type_`) — _description_

**Returns:**

- **_type_** — _description_

### `arord`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/asymp_pdc/arfit.py#L224)

```python
arord(R, m, mcor, ne, pmin, pmax)
```

### `arres`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/asymp_pdc/arfit.py#L284)

```python
arres(w, A, v, k=None)
```

arres computes the time series of residuals:

res[k,:].T = v[k+p,:].T- w - A1*v[k+p-1,:].T - ... - Ap*v[k,:].T

of an AR(p) model with A=[A1 ... Ap].

Also returned is the significance level siglev of the modified
Li-McLeod portmanteau (LMP) statistic.

Correlation matrices for the LMP statistic are computed up to lag
k=20, which can be changed to lag k by using

Modified 17-Dec-99
Author: Tapio Schneider
        tapio@gps.caltech.edu

**Parameters:**

- **w** (`_type_`) — _description_
- **A** (`_type_`) — _description_
- **v** (`_type_`) — _description_
- **k** (`_type_`, default: `None`) — _description_. Defaults to None.

**Raises:**

- `ValueError` — _description_
- `ValueError` — _description_

**Returns:**

- **_type_** — _description_
