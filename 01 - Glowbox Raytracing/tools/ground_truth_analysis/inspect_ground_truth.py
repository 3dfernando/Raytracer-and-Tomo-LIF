import sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..")); from vtkio import read_vtk
c, f = read_vtk(sys.argv[1]); E = f['EMISSION']
x, y, z = c['x'], c['y'], c['z']
print('x', x[0], x[-1], x[1]-x[0]); print('y', y[0], y[-1]); print('z', z[0], z[-1])
print('min/max/mean', E.min(), E.max(), E.mean(), 'nonzero frac', (E > 1e-3*E.max()).mean())
uniq = np.unique(E[::4, ::4, ::4]); print('distinct values (subsampled):', len(uniq), uniq[:10])
fig, ax = plt.subplots(2, 3, figsize=(15, 9))
ax[0,0].imshow(E.sum(0), origin='lower', extent=[x[0],x[-1],y[0],y[-1]]); ax[0,0].set_title('sum over z (x-y)')
ax[0,1].imshow(E.sum(1), origin='lower', extent=[x[0],x[-1],z[0],z[-1]]); ax[0,1].set_title('sum over y (x-z)')
ax[0,2].imshow(E.sum(2), origin='lower', extent=[y[0],y[-1],z[0],z[-1]]); ax[0,2].set_title('sum over x (y-z)')
for i, k in enumerate([64, 128, 192]):
    ax[1,i].imshow(E[k], origin='lower', extent=[x[0],x[-1],y[0],y[-1]]); ax[1,i].set_title(f'z slice {k} (z={z[k]:.4f})')
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=80)
# Centroid of each z-slice -> helix path
w = E.sum((1, 2)); X, Y = np.meshgrid(x, y)
cx = [(E[k]*X).sum()/max(E[k].sum(),1e-30) for k in range(len(z))]; cy = [(E[k]*Y).sum()/max(E[k].sum(),1e-30) for k in range(len(z))]
for k in range(0, len(z), 16): print(f'z={z[k]: .4f}  mass={w[k]:.3g}  centroid=({cx[k]: .4f},{cy[k]: .4f})  r={np.hypot(cx[k],cy[k]):.4f} ang={np.degrees(np.arctan2(cy[k],cx[k])):7.1f}')
