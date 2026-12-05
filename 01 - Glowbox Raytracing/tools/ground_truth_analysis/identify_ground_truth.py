import sys, numpy as np
from scipy.optimize import least_squares
from scipy.special import jv
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); from vtkio import read_vtk
c, f = read_vtk(sys.argv[1]); E = f['EMISSION'].astype(np.float64)
x, y, z = c['x'], c['y'], c['z']; d = x[1]-x[0]
k = 128
Xg, Yg = np.meshgrid(x, y); S = E[k]
sel = np.hypot(Xg, Yg) < 0.035
xs, ys, vs = Xg[sel], Yg[sel], S[sel]
def full(p, Afn):
    cx, cy, ph = p[:3]
    X = xs - cx; Y = ys - cy; r = np.hypot(X, Y); th = np.arctan2(Y, X)
    return Afn(p[3:], r) * (1 + np.cos(5*th + ph))
models = {
 'a sin^2(pi r/L) exp(-(r/b)^2)':  (lambda q, r: q[0]*np.sin(np.pi*r/q[1])**2*np.exp(-(r/q[2])**2), [1, 0.0125, 0.02]),
 'a sin^2(pi r/L) exp(-(r/b)^p)':  (lambda q, r: q[0]*np.sin(np.pi*r/q[1])**2*np.exp(-np.abs(r/q[2])**q[3]), [1, 0.0125, 0.02, 4]),
 'a sin^2(pi r/L) exp(-r/b)':      (lambda q, r: q[0]*np.sin(np.pi*r/q[1])**2*np.exp(-r/q[2]), [1, 0.0125, 0.02]),
 'a J5(k r)^2':                    (lambda q, r: q[0]*jv(5, q[1]*r)**2, [50, 900]),
 'a J1(k r)^2':                    (lambda q, r: q[0]*jv(1, q[1]*r)**2, [5, 300]),
 'a (sin(kr)/(kr))^2-ish sinc':    (lambda q, r: q[0]*np.sinc(q[1]*r)**2 * np.sin(np.pi*r/q[2])**2, [1, 30, 0.0125]),
 'a sin^2(pi r/L) * cos^2(pi r/(2W)) r<W': (lambda q, r: q[0]*np.sin(np.pi*r/q[1])**2*np.where(r<q[2], np.cos(np.pi*r/(2*q[2]))**2, 0), [1, 0.0125, 0.03]),
 'a sin^2(pi r/L) * (1-r/W)^p r<W': (lambda q, r: q[0]*np.sin(np.pi*r/q[1])**2*np.clip(1-r/q[2],0,None)**q[3], [1, 0.0125, 0.03, 1]),
}
for name, (Afn, q0) in models.items():
    p0 = [d/2, d/2, 250*(z[k]-d/2)] + q0
    res = least_squares(lambda p: full(p, Afn) - vs, p0, x_scale='jac')
    print(f'{name:42s} rms={np.sqrt(np.mean(res.fun**2)):.3e} max={np.abs(res.fun).max():.3e}  centre=({res.x[0]/d:.3f}d,{res.x[1]/d:.3f}d) ph={res.x[2]:.4f} q={np.array2string(np.array(res.x[3:]), precision=6)}')
print('expected phase 250*(z-d/2)=', 250*(z[k]-d/2), ' 250*z=', 250*z[k])
