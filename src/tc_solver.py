#!/usr/bin/env python
#
# DEEP REINFORCEMENT LEARNING FOR TAYLOR-COUETTE FLOW
#
# tc_solver.py : solveur spectral de l'ecoulement de Taylor-Couette axisymetrique.
#
# Formulation (sans pression) :
#   psi    : fonction de courant de Stokes,  u_r = -(1/r) dpsi/dz,  u_z = (1/r) dpsi/dr
#   Omega  : r * omega_theta = -E^2 psi,     E^2 = d2/dr2 - (1/r) d/dr + d2/dz2
#   v      : vitesse azimutale
#
#   dOmega/dt = nu E^2 Omega - u.grad(Omega) + 2 u_r Omega / r + d(v^2)/dz
#   dv/dt     = nu (lap - 1/r^2) v - u.grad(v) - u_r v / r
#
# Conditions aux limites : non-glissement psi = dpsi/dr = 0 aux deux parois,
#   v(r_i, z, t) = v_paroi(z, t) (actionneurs), v(r_o) = Omega_o r_o.
#
# Discretisation : collocation de Chebyshev (Gauss-Lobatto) en r, Fourier en z
#   (desaliasage 3/2 en z, optionnel en r). Le systeme (psi, Omega) est resolu de maniere
#   couplee pour chaque nombre d'onde, ce qui impose les 4 conditions de paroi sur psi.
#
# Integration en temps :
#   'sbdf2'   (defaut) : BDF2 implicite pour la diffusion + extrapolation d'ordre 2 des termes
#               non lineaires (Ascher, Ruuth & Wetton 1995). L-stable : les modes raides sont
#               amortis.
#   'imexrk3' : schema de Spalart, Moser & Rogers (1991), celui du code Rayleigh-Benard.
#               Ses etages de type Crank-Nicolson n'amortissent pas les modes raides de la
#               collocation : dans cette discretisation, il devient instable apres
#               quelques centaines d'unites de temps (voir rapport). Conserve pour comparaison.
#
# Adimensionnement : longueur d = r_o - r_i, vitesse U = Omega_i r_i (paroi interieure),
#   temps d/U, donc nu = 1/Re avec Re = Omega_i r_i d / nu.

import numpy as np


def cheb(N):
    """Matrice de derivation de Chebyshev (Trefethen, Spectral Methods in MATLAB)."""
    x = np.cos(np.pi*np.arange(N+1)/N)
    c = np.ones(N+1)
    c[0] = c[-1] = 2.0
    c = c*(-1.0)**np.arange(N+1)
    X = np.tile(x, (N+1, 1)).T
    dX = X - X.T
    D = np.outer(c, 1.0/c)/(dX + np.eye(N+1))
    D = D - np.diag(D.sum(axis=1))
    return D, x


def clencurt(N):
    """Poids de quadrature de Clenshaw-Curtis sur [-1, 1] aux points x_j = cos(pi j / N)."""
    theta = np.pi*np.arange(N+1)/N
    w = np.zeros(N+1)
    ii = np.arange(1, N)
    v = np.ones(N-1)
    if N % 2 == 0:
        w[0] = w[N] = 1.0/(N**2 - 1)
        for k in range(1, N//2):
            v = v - 2.0*np.cos(2*k*theta[ii])/(4*k**2 - 1)
        v = v - np.cos(N*theta[ii])/(N**2 - 1)
    else:
        w[0] = w[N] = 1.0/N**2
        for k in range(1, (N-1)//2 + 1):
            v = v - 2.0*np.cos(2*k*theta[ii])/(4*k**2 - 1)
    w[ii] = 2.0*v/N
    return w


def bary_matrix(x_nodes, x_eval):
    """Matrice d'interpolation barycentrique aux points de Chebyshev-Gauss-Lobatto."""
    N = len(x_nodes) - 1
    w = (-1.0)**np.arange(N+1)
    w[0] *= 0.5
    w[-1] *= 0.5
    P = np.zeros((len(x_eval), N+1))
    for i, xe in enumerate(x_eval):
        diff = xe - x_nodes
        j = np.where(np.abs(diff) < 1e-14)[0]
        if len(j):
            P[i, j[0]] = 1.0
            continue
        tmp = w/diff
        P[i] = tmp/tmp.sum()
    return P


class TaylorCouette:
    """Ecoulement de Taylor-Couette axisymetrique entre deux cylindres coaxiaux."""

    # Coefficients IMEX-RK3 (Spalart, Moser & Rogers 1991)
    alpha = (4/15, 1/15, 1/6)
    beta = (4/15, 1/15, 1/6)
    gamma = (8/15, 5/12, 3/4)
    zeta = (0.0, -17/60, -5/12)
    cstage = (0.0, 8/15, 2/3, 1.0)

    def __init__(self, eta=0.5, Re=165.0, Lz=2*np.pi, Nr=40, Nz=64, dt=0.02,
                 omega_o=0.0, padding=1.5, rpadding=1.0, scheme='sbdf2'):
        assert Nz % 2 == 0
        assert scheme in ('sbdf2', 'imexrk3')
        self.eta, self.Re, self.Lz = eta, Re, Lz
        self.N, self.Nz, self.dt = Nr, Nz, dt
        self.scheme = scheme
        self.nu = 1.0/Re
        self.ri = eta/(1.0 - eta)
        self.ro = 1.0/(1.0 - eta)
        self.n = Nr + 1

        # Grille radiale : indice 0 = cylindre exterieur, indice N = cylindre interieur
        D, x = cheb(Nr)
        self.x = x
        self.r = 0.5*(self.ri + self.ro) + 0.5*x
        self.D1 = 2.0*D
        self.D2 = self.D1 @ self.D1
        self.wr = 0.5*clencurt(Nr)          # integrale en r : sum(wr * f)
        self.rc = self.r[:, None]

        # Desaliasage radial optionnel : produits evalues sur une grille de Gauss-Lobatto
        # plus fine puis troncature des coefficients de Chebyshev au-dela du degre Nr.
        self.rpad = rpadding > 1.0
        if self.rpad:
            Mr = int(round(rpadding*Nr))
            _, xf = cheb(Mr)
            self.Up = bary_matrix(x, xf)
            Tc = np.cos(np.outer(np.arange(Nr+1), np.arccos(np.clip(x, -1, 1))))
            cf = np.ones(Mr+1)
            cf[0] = cf[-1] = 2.0
            V2C = (2.0/Mr)*np.cos(np.pi*np.outer(np.arange(Nr+1), np.arange(Mr+1))/Mr)/cf[None, :]
            V2C[0] *= 0.5
            self.Down = Tc.T @ V2C
            self.rf = (0.5*(self.ri + self.ro) + 0.5*xf)[:, None]
        else:
            self.rf = self.rc

        # Fourier en z
        self.Nk = Nz//2 + 1
        self.k = 2*np.pi/Lz*np.arange(self.Nk)
        self.ik = 1j*self.k[None, :]
        self.k2 = (self.k**2)[None, :]
        self.mask = np.ones(self.Nk)
        self.mask[-1] = 0.0                  # mode de Nyquist annule
        self.Mz = int(round(padding*Nz))
        if self.Mz % 2:
            self.Mz += 1
        self.z = Lz*np.arange(Nz)/Nz

        # Ecoulement de Couette circulaire (laminaire) : v0 = A r + B / r
        self.vi = 1.0
        self.vo = omega_o*self.ro
        self.A = (self.vo*self.ro - self.vi*self.ri)/(self.ro**2 - self.ri**2)
        self.B = self.vi*self.ri - self.A*self.ri**2
        self.v_lam = self.A*self.r + self.B/self.r
        # Courant de vitesse angulaire laminaire J_lam = 2 nu B (Eckhardt, Grossmann & Lohse 2007)
        self.J_lam = 2.0*self.nu*self.B

        self._build_operators()

        # Etat
        self.t = 0.0
        self.psi = np.zeros((self.n, self.Nk), complex)
        self.Om = np.zeros((self.n, self.Nk), complex)
        self.v = np.zeros((self.n, self.Nk), complex)
        self.v[:, 0] = self.v_lam
        self.prev = None
        self.set_wall(np.ones(Nz)*self.vi, ramp=0.0)

    # ------------------------------------------------------------------ operateurs
    def _build_operators(self):
        """Inverses des operateurs implicites (a0 I - c E^2) et (a0 I - c L) pour chaque k."""
        n, N = self.n, self.N
        I = np.eye(n)
        D1, D2 = self.D1, self.D2
        R1 = np.diag(1.0/self.r)
        R2 = np.diag(1.0/self.r**2)
        if self.scheme == 'imexrk3':
            coefs = [(1.0, b*self.dt*self.nu) for b in self.beta]
        else:
            coefs = [(1.0, self.dt*self.nu), (1.5, self.dt*self.nu)]    # SBDF1 puis SBDF2
        self.MinvO, self.Minvv = [], []
        for a0, c in coefs:
            MO = np.zeros((self.Nk, 2*n, 2*n))
            Mv = np.zeros((self.Nk, n, n))
            for kk, k in enumerate(self.k):
                E2 = D2 - R1 @ D1 - k**2*I
                L = D2 + R1 @ D1 - R2 - k**2*I
                M = np.zeros((2*n, 2*n))
                # lignes 0..N : equation pour Omega ; lignes de bord -> dpsi/dr = 0
                M[0:n, n:2*n] = a0*I - c*E2
                M[0, :] = 0.0
                M[0, 0:n] = D1[0]
                M[N, :] = 0.0
                M[N, 0:n] = D1[N]
                # lignes n..2n-1 : E^2 psi + Omega = 0 ; lignes de bord -> psi = 0
                M[n:2*n, 0:n] = E2
                M[n:2*n, n:2*n] = I
                M[n, :] = 0.0
                M[n, 0] = 1.0
                M[2*n-1, :] = 0.0
                M[2*n-1, N] = 1.0
                MO[kk] = np.linalg.inv(M)
                V = a0*I - c*L
                V[0, :] = 0.0
                V[0, 0] = 1.0
                V[N, :] = 0.0
                V[N, N] = 1.0
                Mv[kk] = np.linalg.inv(V)
            self.MinvO.append(MO)
            self.Minvv.append(Mv)

    @staticmethod
    def _bsolve(Minv, R):
        """Applique Minv[k] a R[:, k] pour tous les k (matrices reelles, second membre complexe)."""
        Rri = np.stack([R.real.T, R.imag.T], axis=-1)
        S = np.matmul(Minv, Rri)
        return (S[..., 0] + 1j*S[..., 1]).T

    def E2(self, f):
        return self.D2 @ f - (self.D1 @ f)/self.rc - self.k2*f

    def Lv(self, f):
        return self.D2 @ f + (self.D1 @ f)/self.rc - f/self.rc**2 - self.k2*f

    # ------------------------------------------------------------------ transformees
    def to_phys(self, fh, M=None):
        """Coefficients de Fourier (normalises) -> espace physique sur M points en z."""
        M = self.Mz if M is None else M
        Mk = M//2 + 1
        pad = np.zeros(fh.shape[:-1] + (Mk,), complex)
        m = min(Mk, self.Nk)
        pad[..., :m] = fh[..., :m]
        return np.fft.irfft(pad, n=M, axis=-1)*M

    def to_spec(self, f):
        """Espace physique (M points en z) -> coefficients de Fourier tronques a Nk."""
        M = f.shape[-1]
        fh = np.fft.rfft(f, axis=-1)/M
        out = np.zeros(f.shape[:-1] + (self.Nk,), complex)
        m = min(fh.shape[-1], self.Nk)
        out[..., :m] = fh[..., :m]
        return out*self.mask

    # ------------------------------------------------------------------ paroi actionnee
    def set_wall(self, wall_phys, ramp=0.0):
        """Nouvelle vitesse de paroi interieure v(r_i, z) (Nz valeurs), atteinte en `ramp` unites de temps."""
        wh = np.fft.rfft(np.asarray(wall_phys, float))/self.Nz
        wh = wh*self.mask
        if not hasattr(self, 'wall_new'):
            self.wall_old = wh.copy()
        else:
            self.wall_old = self.wall_at(self.t)
        self.wall_new = wh
        self.wall_t0 = self.t
        self.wall_ramp = ramp

    def wall_at(self, t):
        if self.wall_ramp <= 0.0:
            return self.wall_new
        s = min(max((t - self.wall_t0)/self.wall_ramp, 0.0), 1.0)
        return self.wall_old + s*(self.wall_new - self.wall_old)

    def wall_profile(self, t=None):
        """Vitesse de paroi interieure en espace physique (Nz valeurs)."""
        wh = self.wall_at(self.t if t is None else t)
        return self.to_phys(wh[None, :], self.Nz)[0]

    # ------------------------------------------------------------------ dynamique
    def velocity(self, psi=None):
        psi = self.psi if psi is None else psi
        ur = -self.ik*psi/self.rc
        uz = (self.D1 @ psi)/self.rc
        return ur, uz

    def nonlinear(self):
        ik = self.ik
        ur_h, uz_h = self.velocity()
        stack = np.array([ur_h, uz_h, self.v, self.D1 @ self.v, ik*self.v,
                          self.Om, self.D1 @ self.Om, ik*self.Om])
        if self.rpad:
            stack = np.matmul(self.Up, stack)
        ur, uz, v, dvdr, dvdz, Om, dOdr, dOdz = self.to_phys(stack)
        rf = self.rf
        Nv = -(ur*dvdr + uz*dvdz + ur*v/rf)
        NO = -(ur*dOdr + uz*dOdz) + 2.0*ur*Om/rf
        F = self.to_spec(np.array([Nv, NO, v*v]))
        if self.rpad:
            F = np.matmul(self.Down, F)
        return F[1] + ik*F[2], F[0]

    def _solve(self, s, rhsO, rhsv, t_new):
        """Resolution implicite : (psi, Omega) couples puis v, avec les conditions aux limites."""
        n, N = self.n, self.N
        R = np.zeros((2*n, self.Nk), complex)
        R[0:n] = rhsO
        R[0] = 0.0
        R[N] = 0.0
        sol = self._bsolve(self.MinvO[s], R)
        self.psi = sol[:n]*self.mask
        self.Om = sol[n:]*self.mask
        rhsv = rhsv.copy()
        rhsv[0] = 0.0
        rhsv[0, 0] = self.vo
        rhsv[N] = self.wall_at(t_new)
        self.v = self._bsolve(self.Minvv[s], rhsv)*self.mask

    def step(self):
        if self.scheme == 'sbdf2':
            self._step_sbdf2()
        else:
            self._step_rk3()

    def _step_sbdf2(self):
        dt = self.dt
        NO, Nv = self.nonlinear()
        if self.prev is None:          # premier pas : SBDF1 (Euler implicite / explicite)
            s = 0
            rhsO = self.Om + dt*NO
            rhsv = self.v + dt*Nv
        else:
            s = 1
            Om1, v1, NO1, Nv1 = self.prev
            rhsO = 2.0*self.Om - 0.5*Om1 + dt*(2.0*NO - NO1)
            rhsv = 2.0*self.v - 0.5*v1 + dt*(2.0*Nv - Nv1)
        self.prev = (self.Om, self.v, NO, Nv)
        self._solve(s, rhsO, rhsv, self.t + dt)
        self.t += dt

    def _step_rk3(self):
        dt, nu = self.dt, self.nu
        NOp = Nvp = 0.0
        for s in range(3):
            NO, Nv = self.nonlinear()
            rhsO = self.Om + dt*(self.alpha[s]*nu*self.E2(self.Om) + self.gamma[s]*NO + self.zeta[s]*NOp)
            rhsv = self.v + dt*(self.alpha[s]*nu*self.Lv(self.v) + self.gamma[s]*Nv + self.zeta[s]*Nvp)
            self._solve(s, rhsO, rhsv, self.t + self.cstage[s+1]*dt)
            NOp, Nvp = NO, Nv
        self.t += dt

    # ------------------------------------------------------------------ initialisation
    def initialize(self, amp=1e-3, seed=None):
        """Couette circulaire + perturbation aleatoire de v nulle aux parois."""
        rng = np.random.RandomState(seed)
        self.t = 0.0
        self.prev = None
        self.psi[:] = 0.0
        self.Om[:] = 0.0
        vphys = self.v_lam[:, None] + amp*rng.randn(self.n, self.Nz)*(1.0 - self.x[:, None]**2)
        self.v = np.fft.rfft(vphys, axis=-1)/self.Nz*self.mask
        self.v[0, :] = 0.0
        self.v[0, 0] = self.vo
        self.v[-1] = self.wall_new

    def get_state(self):
        return dict(psi=self.psi.copy(), Om=self.Om.copy(), v=self.v.copy(), t=self.t,
                    wall=self.wall_new.copy())

    def set_state(self, st):
        self.psi = np.array(st['psi']).copy()
        self.Om = np.array(st['Om']).copy()
        self.v = np.array(st['v']).copy()
        self.t = float(st['t'])
        self.wall_new = np.array(st['wall']).copy()
        self.wall_old = self.wall_new.copy()
        self.wall_t0 = self.t
        self.wall_ramp = 0.0
        self.prev = None

    def save(self, filename):
        np.savez(filename, **self.get_state())

    def load(self, filename):
        self.set_state(dict(np.load(filename)))

    # ------------------------------------------------------------------ diagnostics
    @staticmethod
    def zmean_product(fh, gh):
        """Moyenne axiale de f*g a partir des coefficients de Fourier (Parseval)."""
        return np.real(fh[:, 0]*np.conj(gh[:, 0])) + 2.0*np.real(np.sum(fh[:, 1:]*np.conj(gh[:, 1:]), axis=1))

    def angular_current(self):
        """J(r) = r^3 ( <u_r omega>_z - nu d<omega>_z/dr ), omega = v / r."""
        ur_h, _ = self.velocity()
        om_h = self.v/self.rc
        flux = self.zmean_product(ur_h, om_h)
        dom = self.D1 @ np.real(om_h[:, 0])
        return self.r**3*(flux - self.nu*dom)

    def nusselt(self):
        """Nombre de Nusselt angulaire Nu_w = J / J_lam : (moyenne en r, paroi int., paroi ext.)."""
        Nu_r = self.angular_current()/self.J_lam
        return float(np.sum(self.wr*Nu_r)), float(Nu_r[-1]), float(Nu_r[0])

    def local_nusselt(self, edges):
        """Nu_w moyenne en r et sur chaque intervalle axial [edges[i], edges[i+1]]."""
        M = 2*self.Nz
        ur_h, _ = self.velocity()
        om_h = self.v/self.rc
        ur = self.to_phys(ur_h, M)
        om = self.to_phys(om_h, M)
        prod_h = np.fft.rfft(ur*om, axis=-1)/M
        kM = 2*np.pi/self.Lz*np.arange(prod_h.shape[-1])
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            W1 = self._seg_weights(kM, a, b)
            W2 = self._seg_weights(self.k, a, b)
            flux = np.real(prod_h @ W1)
            om_seg = np.real(om_h @ W2)
            J = self.r**3*(flux - self.nu*(self.D1 @ om_seg))
            out.append(float(np.sum(self.wr*J)/self.J_lam))
        return np.array(out)

    @staticmethod
    def _seg_weights(k, a, b):
        W = np.empty(len(k), complex)
        W[0] = 1.0
        kk = k[1:]
        W[1:] = 2.0*(np.exp(1j*kk*b) - np.exp(1j*kk*a))/(1j*kk*(b - a))
        return W

    def kinetic_energy(self):
        """Energie cinetique moyenne de l'ecoulement meridien (u_r, u_z), ponderee par r."""
        ur_h, uz_h = self.velocity()
        e = self.zmean_product(ur_h, ur_h) + self.zmean_product(uz_h, uz_h)
        return float(0.5*np.sum(self.wr*self.r*e)/np.sum(self.wr*self.r))

    def fields(self, M=None):
        """Champs physiques (n x M) : u_r, u_z, v, psi."""
        M = self.Nz if M is None else M
        ur_h, uz_h = self.velocity()
        return self.to_phys(np.array([ur_h, uz_h, self.v, self.psi]), M)

    def make_probes(self, nr, nz):
        """Grille de sondes : nr rayons x nz positions axiales, a l'interieur de l'entrefer."""
        rp = self.ri + (np.arange(nr) + 0.5)/nr*(self.ro - self.ri)
        zp = self.Lz*(np.arange(nz) + 0.5)/nz
        xp = 2.0*(rp - 0.5*(self.ri + self.ro))
        self.Pr = bary_matrix(self.x, xp)
        c = np.full(self.Nk, 2.0)
        c[0] = 1.0
        self.Ez = c[:, None]*np.exp(1j*np.outer(self.k, zp))
        self.rp, self.zp = rp, zp

    def probes(self):
        """Valeurs (3, nr, nz) de u_r, u_z, v aux sondes."""
        ur_h, uz_h = self.velocity()
        return np.array([np.real(self.Pr @ f @ self.Ez) for f in (ur_h, uz_h, self.v)])
