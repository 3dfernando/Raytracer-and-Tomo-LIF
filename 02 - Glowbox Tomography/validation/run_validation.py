"""Validation suite for CUDA_Tomography_R04.

Run:  python validation/run_validation.py [tests, e.g. P Q]     (default: all)
  P  projector: R04 FORWARD mode vs CUDA_Raytracer_R18 renders, adjoint test, row/column sums
  Q  reconstruction quality: ART / SART / MART / SMART on the blob and helix phantoms (R18 renders as input)
  R  comparison with the original R03 solver on the same data
  D  DaVis calibrations: synthetic polynomial / pinhole calibration files vs the RAYTRACE camera model
  C  R03 with the same DaVis files (run after D), and run-to-run determinism of R03 and R04
  N  robustness: noise and fewer cameras
Outputs: validation/runs/, validation/figures/, validation/results.json
"""
import os, sys, json, time, shutil
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tomolib import *  # noqa

RESULTS_FILE = os.path.join(HERE, 'results.json')
results = json.load(open(RESULTS_FILE)) if os.path.exists(RESULTS_FILE) else {}
def save_results():
    json.dump(results, open(RESULTS_FILE, 'w'), indent=1, default=float)

BLOBS = [(0.000, 0.000, 0.000, 0.004, 1.0), (0.020, 0.010, -0.015, 0.003, 0.7), (-0.015, -0.020, 0.018, 0.002, 1.5)]
PH = os.path.join(RUNS, '_phantoms'); os.makedirs(PH, exist_ok=True)
IMG = 512   # pixels per side of the test cameras (0.34 mm per pixel at the box centre; voxel at 128^3 = 0.78 mm)


def cams(W=IMG, n=4):
    c = standard_cameras(W=W, H=W)
    return c[:n]


def phantom(kind, n, size=0.1):
    path = os.path.join(PH, f'{kind}_{n}.vtk')
    if not os.path.exists(path):
        x = y = z = cell_centres(n, size, 0.0)
        E = helix_field(x, y, z) if kind == 'helix' else gaussian_field(x, y, z, BLOBS)
        write_vtk(path, x, y, z, {'EMISSION': E.astype(np.float32)}, description=f'{kind} phantom')
    return path


def dataset(kind, n, W=IMG, ncam=4):
    """R18 renders of a phantom (cached)."""
    d = os.path.join(RUNS, '_data', f'{kind}{n}_{W}px_{ncam}cam')
    if not os.path.exists(os.path.join(d, f'Render_Camera_{ncam - 1}_F0.pfm')):
        os.makedirs(d, exist_ok=True)
        t = render(cams(W, ncam), phantom(kind, n), d)
        print(f'  rendered {kind}{n} {W}px x{ncam} in {t:.1f} s')
    return d


# ------------------------------------------------------------------------------------------- P: projector
def test_P():
    print('== P: projector')
    R = {}
    for kind, n in [('blobs', 128), ('helix', 256)]:
        data = dataset(kind, n)
        d = fresh(f'P_{kind}{n}')
        out, t = tomo(cams(), {'RP_Mode': 'FORWARD', 'RP_ForwardVolumeFile': phantom(kind, n),
                                'RP_ForwardOutputFile': 'Forward_Camera_<Camera>.pfm'}, d, 'forward')
        errs = []
        for c in range(4):
            a = read_pfm(os.path.join(data, f'Render_Camera_{c}_F0.pfm'))
            b = read_pfm(os.path.join(d, f'Forward_Camera_{c}.pfm'))
            m = a.max()
            errs.append({'rms': float(np.sqrt(np.mean((a - b) ** 2)) / m), 'max': float(np.abs(a - b).max() / m)})
        R[f'forward_vs_R18_{kind}{n}'] = {'rms': float(np.sqrt(np.mean([e['rms'] ** 2 for e in errs]))),
                                          'max': max(e['max'] for e in errs)}
        print(f'  {kind}{n}: R04 forward vs R18: rms {R[f"forward_vs_R18_{kind}{n}"]["rms"]:.2e}  max {R[f"forward_vs_R18_{kind}{n}"]["max"]:.2e}')
        if kind == 'helix':
            fig, ax = plt.subplots(1, 3, figsize=(13, 4))
            a = read_pfm(os.path.join(data, 'Render_Camera_0_F0.pfm')); b = read_pfm(os.path.join(d, 'Forward_Camera_0.pfm'))
            for k, (im, ti) in enumerate([(a, 'R18 render'), (b, 'R04 forward projection'), (b - a, 'difference')]):
                h = ax[k].imshow(im, cmap='inferno' if k < 2 else 'RdBu_r'); ax[k].set_title(ti); plt.colorbar(h, ax=ax[k])
            fig.suptitle('Helix 256^3, camera 0'); fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'P_forward_helix.png'), dpi=110); plt.close(fig)
    # adjoint test on the reconstruction grid (128^3) and a non-cubic, offset grid
    for tag, rp in [('cube128', {'RP_BoxGridPoints': 128}),
                    ('offset_rect', {'RP_BoxGridPoints': [96, 64, 80], 'RP_BoxSize': [0.08, 0.06, 0.07], 'RP_BoxOrigin': [0.01, -0.005, 0.008]})]:
        d = fresh(f'P_adjoint_{tag}')
        out, t = tomo(cams(), dict({'RP_Mode': 'ADJOINT_TEST'}, **rp), d, 'adjoint')
        line = [l for l in out.splitlines() if l.startswith('ADJOINT')][0]
        line2 = [l for l in out.splitlines() if l.startswith('ROW/COLUMN')][0]
        R[f'adjoint_{tag}'] = float(line.split('=')[-1]); R[f'rowcol_{tag}'] = float(line2.split('=')[-1])
        print('  ' + tag + ': ' + line + '\n  ' + line2)
    results['P'] = R; save_results()


# ------------------------------------------------------------------------------------------- Q: quality
ALGS = [('SART', 50, 1.0), ('SMART', 50, 1.0), ('ART', 10, 0.5), ('MART', 10, 1.0)]


def recon(data, name, d, alg, it, lam, kind, ncam=4, extra=None, cam_list=None):
    rp = {'RP_TomographyAlgorithm': alg, 'RP_ReconstructionIterations': it, 'RP_GammaRelaxation': lam,
          'RP_BoxGridPoints': 128, 'RP_CameraFileName': os.path.join(data, 'Render_Camera_<Camera>_F<Frame>.pfm'),
          'RP_GroundTruthFile': phantom(kind, 128), 'RP_QualityLogFile': name + '.csv', 'RP_BoxOutputFile': name + '_<Frame>.vtk'}
    rp.update(extra or {})
    out, t = tomo(cam_list or cams(n=ncam), rp, d, name)
    q = read_quality(os.path.join(d, name + '.csv'))
    return q, t


def test_Q():
    print('== Q: reconstruction quality (4 cameras, 512^2 px, R18 renders of 256^3 phantoms, reconstruction 128^3)')
    R = {}
    for kind in ['blobs', 'helix']:
        data = dataset(kind, 256)
        d = fresh(f'Q_{kind}')
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for alg, it, lam in ALGS:
            q, t = recon(data, alg, d, alg, it, lam, kind)
            last = q[-1]
            R[f'{kind}_{alg}'] = {'iterations': it, 'lambda': lam, 'Q': last['Q'], 'NRMSE': last['NRMSE'],
                                  'NRMSE_scaled': last['NRMSE_scaled'], 'scale': last['scale'],
                                  'reproj': float(np.mean([last[f'reproj_cam{c}'] for c in range(4)])),
                                  'time_per_iteration_s': last['time_s'] / it,
                                  'Q_curve': [r['Q'] for r in q], 'time_curve': [r['time_s'] for r in q]}
            print(f'  {kind:5s} {alg:5s} it={it:3d} lambda={lam}: Q={last["Q"]:.4f} NRMSE={last["NRMSE"]:.4f} '
                  f'scaled={last["NRMSE_scaled"]:.4f} reproj={R[f"{kind}_{alg}"]["reproj"]:.4f}  {last["time_s"] / it:.2f} s/it')
            ax[0].plot([r['iteration'] for r in q], [r['Q'] for r in q], label=alg)
            ax[1].semilogy([r['iteration'] for r in q], [np.mean([r[f'reproj_cam{c}'] for c in range(4)]) for r in q], label=alg)
        ax[0].set_xlabel('iteration'); ax[0].set_ylabel('Q'); ax[0].legend(); ax[0].grid(alpha=.3)
        ax[1].set_xlabel('iteration'); ax[1].set_ylabel('reprojection error ||b-Ax||/||b||'); ax[1].grid(alpha=.3)
        fig.suptitle(f'{kind}: 4 cameras'); fig.tight_layout(); fig.savefig(os.path.join(FIGS, f'Q_{kind}_convergence.png'), dpi=110); plt.close(fig)
        slices(d, kind, [a[0] for a in ALGS], f'Q_{kind}_slices.png')
    results['Q'] = R; save_results()


def slices(d, kind, names, figname):
    g = read_vtk(phantom(kind, 128))[1]['EMISSION']
    vols = [('ground truth', g)] + [(n, read_vtk(os.path.join(d, n + '_0.vtk'))[1]['EMISSION']) for n in names]
    fig, ax = plt.subplots(2, len(vols), figsize=(3 * len(vols), 6))
    vmax = g.max()
    for k, (t, v) in enumerate(vols):
        ax[0, k].imshow(v[64], origin='lower', cmap='inferno', vmin=0, vmax=vmax); ax[0, k].set_title(t)
        ax[1, k].imshow(v[:, 64, :], origin='lower', cmap='inferno', vmin=0, vmax=vmax)
        for a in ax[:, k]: a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel('z = 0 (x-y)'); ax[1, 0].set_ylabel('y = 0 (x-z)')
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, figname), dpi=100); plt.close(fig)


def ring_cameras(n, W=IMG):
    """n cameras spread over the sphere (Fibonacci lattice), same distance and lens as standard_cameras."""
    r = 1.3225; out = []
    for i in range(n):
        z = 1 - 2 * (i + 0.5) / n; z = 0.8 * z  # keep away from the poles (|elevation| < 53 deg)
        a = i * np.pi * (3 - np.sqrt(5))
        s = np.sqrt(1 - z * z)
        out.append(Camera([r * s * np.cos(a), r * s * np.sin(a), r * z], W=W, H=W))
    return out


# ------------------------------------------------------------------------------------------- N: cameras and noise
def test_N():
    print('== N: number of cameras and image noise (SMART 30 it, SART 30 it)')
    R = {}
    # (1) camera count: Q must approach 1 when the problem becomes well determined
    for kind in ['helix', 'blobs']:
        for n in [2, 4, 8, 16, 32]:
            cl = ring_cameras(n)
            data = os.path.join(RUNS, '_data', f'{kind}256_{IMG}px_ring{n}')
            if not os.path.exists(os.path.join(data, f'Render_Camera_{n - 1}_F0.pfm')):
                render(cl, phantom(kind, 256), data)
            d = fresh(f'N_{kind}_cams{n}')
            for alg in ['SART', 'SMART']:
                q, t = recon(data, alg, d, alg, 30, 1.0, kind, cam_list=cl)
                R[f'{kind}_{alg}_cams{n}'] = q[-1]['Q']
                print(f'  {kind} {alg} {n:2d} cameras: Q={q[-1]["Q"]:.4f}  NRMSE={q[-1]["NRMSE"]:.4f}  ({t:.1f} s)')
    # (2) Gaussian image noise on the 4-camera helix data (relative to the image maximum)
    data = dataset('helix', 256)
    rng = np.random.default_rng(1)
    for sigma in [0.0, 0.01, 0.03, 0.1]:
        nd = os.path.join(RUNS, '_data', f'helix256_noise{sigma}')
        os.makedirs(nd, exist_ok=True)
        for c in range(4):
            a = read_pfm(os.path.join(data, f'Render_Camera_{c}_F0.pfm'))
            a = np.clip(a + rng.normal(0, sigma * a.max(), a.shape), 0, None)
            write_pfm(os.path.join(nd, f'Render_Camera_{c}_F0.pfm'), a)
        d = fresh(f'N_noise{sigma}')
        for alg, it in [('SART', 30), ('SMART', 30)]:
            for blur in [0, 1.0]:
                q, t = recon(nd, f'{alg}_blur{blur}', d, alg, it, 1.0, 'helix', extra={'RP_Blur': blur} if blur else None)
                best = max(q, key=lambda r: r['Q'])
                R[f'noise{sigma}_{alg}_blur{blur}'] = {'Q_final': q[-1]['Q'], 'Q_best': best['Q'], 'best_iteration': int(best['iteration'])}
                print(f'  noise {sigma:4.2f} {alg:5s} blur {blur}: Q final {q[-1]["Q"]:.4f}, best {best["Q"]:.4f} at it {int(best["iteration"])}')
    results['N'] = R; save_results()
    # figure: Q vs camera count
    fig, ax = plt.subplots(figsize=(6, 4))
    for kind in ['helix', 'blobs']:
        for alg, ls in [('SART', '-'), ('SMART', '--')]:
            ns = [2, 4, 8, 16, 32]
            ax.plot(ns, [R[f'{kind}_{alg}_cams{n}'] for n in ns], ls, marker='o', label=f'{kind} {alg}')
    ax.set_xscale('log', base=2); ax.set_xlabel('cameras'); ax.set_ylabel('Q after 30 iterations'); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, 'N_cameras.png'), dpi=110); plt.close(fig)


# ------------------------------------------------------------------------------------------- R: R03 comparison
R03 = os.path.join(HERE, '_bin', 'Tomography03.exe')
R03_CASES = [  # (label, algorithm, gamma, iterations, blur)
    ('MART g0.1 4it blur1 (shipped Arguments.conf)', 'MART', 0.1, 4, 1),
    ('MART g0.1 10it', 'MART', 0.1, 10, 0),
    ('MART g1 2it', 'MART', 1.0, 2, 0),
    ('ART g0.1 10it', 'ART', 0.1, 10, 0),
    ('ART g0.5 10it', 'ART', 0.5, 10, 0)]
R04_CASES = [
    ('MART g1 10it', 'MART', 1.0, 10, 0),
    ('ART g0.5 10it', 'ART', 0.5, 10, 0),
    ('SMART g1 50it', 'SMART', 1.0, 50, 0),
    ('SART g1 50it', 'SART', 1.0, 50, 0)]


def r03_eval(path, kind):
    """R03 computes voxel i at BoxMin + i L/(N-1) (node grid) but writes (i+0.5) L/N coordinates; evaluate at both."""
    coords, f = read_vtk(path)
    x = f['EMISSION'].astype(np.float64)
    node = np.linspace(-0.05, 0.05, 128)
    fn = helix_field if kind == 'helix' else (lambda a, b, c: gaussian_field(a, b, c, BLOBS))
    qn = quality(x, fn(node, node, node)); qv = quality(x, fn(coords['x'], coords['y'], coords['z']))
    return {'Q_node': qn['Q'], 'Q_vtk': qv['Q'], 'NRMSE_scaled_node': qn['NRMSE_scaled'], 'NRMSE_scaled_vtk': qv['NRMSE_scaled'],
            'max': float(x.max()), 'nan': int(np.isnan(x).sum())}


def test_R():
    print('== R: R03 vs R04 on the same R18 renders (4 cameras, 512^2, reconstruction 128^3, RASTER order)')
    R = results.get('R', {})
    # R03 reads pixel/256 and its system-matrix coefficients include the step length (l.1431-1439), so absolute images x256 are its native scale
    for kind in ['helix', 'blobs']:
        data = dataset(kind, 256)
        d = fresh(f'R_{kind}')
        for c in range(4):
            a = read_pfm(os.path.join(data, f'Render_Camera_{c}_F0.pfm'))
            write_pfm(os.path.join(d, f'In_Camera_{c}_F0.pfm'), a * 256)
            shutil.copy(os.path.join(data, f'Render_Camera_{c}_F0.bmp'), d)  # R03 cannot read paths with spaces
        for k, (label, alg, g, it, blur) in enumerate(R03_CASES + [('MART g0.1 4it blur1, 8-bit BMP previews', 'MART', 0.1, 4, 1)]):
            bmp = 'BMP' in label
            rp = {'Glowbox_FrameCount': 1, 'RP_BoxSize': 0.1, 'RP_BoxOrigin': '0 0 0', 'RP_BoxGridPoints': '128 128 128',
                  'RP_GammaRelaxation': g, 'RP_ReconstructionIterations': it, 'RP_BoxOutputFile': f'R03_case{k}_<Frame>.vtk',
                  'RP_CameraFileName': ('Render_Camera_<Camera>_F<Frame>.bmp' if bmp else 'In_Camera_<Camera>_F<Frame>.pfm'),
                  'RP_TomographyAlgorithm': alg, 'RP_PixelOrder': 'RASTER', 'RP_Blur': blur, 'RP_CameraModel': 'RAYTRACE'}
            write_tomo_conf(os.path.join(d, 'Arguments.conf'), cams(), rp)
            out, t = run([R03], d, f'r03_case{k}.log', timeout=7200)
            e = r03_eval(os.path.join(d, f'R03_case{k}_0.vtk'), kind); e['time_s'] = t
            R[f'{kind}_R03_{label}'] = e
            print(f'  {kind} R03 {label:45s}: Q(node grid) {e["Q_node"]:.4f}  Q(VTK coords) {e["Q_vtk"]:.4f}  NRMSE_scaled {e["NRMSE_scaled_node"]:.4f}  max {e["max"]:.3g}  {t:.0f} s')
        for label, alg, g, it, blur in R04_CASES:
            name = 'R04_' + alg
            q, t = recon(data, name, d, alg, it, g, kind, extra={'RP_PixelOrder': 'RASTER'})
            R[f'{kind}_R04_{label}'] = {'Q': q[-1]['Q'], 'NRMSE': q[-1]['NRMSE'], 'NRMSE_scaled': q[-1]['NRMSE_scaled'], 'time_s': t}
            print(f'  {kind} R04 {label:45s}: Q {q[-1]["Q"]:.4f}  NRMSE {q[-1]["NRMSE"]:.4f}  NRMSE_scaled {q[-1]["NRMSE_scaled"]:.4f}  {t:.0f} s')
        results['R'] = R; save_results()
        # slice figure: R03 shipped settings, R03 MART g0.1 10it, R04 MART, R04 SMART
        g = read_vtk(phantom(kind, 128))[1]['EMISSION']
        vols = [('truth', g), ('R03 MART g0.1 4it blur1', read_vtk(os.path.join(d, 'R03_case0_0.vtk'))[1]['EMISSION']),
                ('R03 MART g0.1 10it', read_vtk(os.path.join(d, 'R03_case1_0.vtk'))[1]['EMISSION']),
                ('R04 MART g1 10it', read_vtk(os.path.join(d, 'R04_MART_0.vtk'))[1]['EMISSION']),
                ('R04 SMART 50it', read_vtk(os.path.join(d, 'R04_SMART_0.vtk'))[1]['EMISSION'])]
        fig, ax = plt.subplots(2, len(vols), figsize=(3 * len(vols), 6))
        for k, (t, v) in enumerate(vols):
            s = (g * v).sum() / (v * v).sum()  # display on the truth's scale
            ax[0, k].imshow(s * v[64], origin='lower', cmap='inferno', vmin=0, vmax=g.max()); ax[0, k].set_title(t, fontsize=9)
            ax[1, k].imshow(s * v[:, 64], origin='lower', cmap='inferno', vmin=0, vmax=g.max())
            for a in ax[:, k]: a.set_xticks([]); a.set_yticks([])
        fig.tight_layout(); fig.savefig(os.path.join(FIGS, f'R_{kind}_R03_vs_R04.png'), dpi=100); plt.close(fig)


# ------------------------------------------------------------------------------------------- C: R03 camera models
def test_C():
    """R03 with the DaVis model files (axial cameras of test D, which must run first) and R03 determinism."""
    print('== C: R03 with synthetic DaVis calibrations (axial cameras) and R03 run-to-run determinism')
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    from make_davis_calibration import axial_cameras
    R = {}
    cl = axial_cameras(IMG)
    data = os.path.join(RUNS, '_data', f'helix256_{IMG}px_axial'); cal = os.path.join(RUNS, '_calib', 'axial')
    d = fresh('C_R03_models')
    for c in range(4):
        write_pfm(os.path.join(d, f'In_Camera_{c}_F0.pfm'), read_pfm(os.path.join(data, f'Render_Camera_{c}_F0.pfm')) * 256)
    shutil.copy(os.path.join(cal, 'PinholeCalibration_R18.conf'), os.path.join(d, 'Pinhole.conf'))
    shutil.copy(os.path.join(cal, 'PolynomialCalibration_R18.conf'), os.path.join(d, 'PolyDescending.conf'))
    L = open(os.path.join(d, 'PolyDescending.conf')).read().splitlines()
    body = sorted(L[3:], key=lambda l: (int(l.split()[0]), float(l.split()[2])))
    open(os.path.join(d, 'PolyAscending.conf'), 'w').write('\n'.join(L[:3] + body) + '\n')
    base = {'Glowbox_FrameCount': 1, 'RP_BoxSize': 0.1, 'RP_BoxOrigin': '0 0 0', 'RP_BoxGridPoints': '128 128 128',
            'RP_GammaRelaxation': 0.1, 'RP_ReconstructionIterations': 10, 'RP_CameraFileName': 'In_Camera_<Camera>_F<Frame>.pfm',
            'RP_TomographyAlgorithm': 'MART', 'RP_PixelOrder': 'RASTER', 'RP_Blur': 0}
    for tag, cm in [('RAYTRACE', 'RAYTRACE'), ('PINHOLE', 'MODELFILE Pinhole.conf'),
                    ('POLYNOMIAL planes descending (DaVis order)', 'MODELFILE PolyDescending.conf'),
                    ('POLYNOMIAL planes ascending', 'MODELFILE PolyAscending.conf')]:
        k = len([x for x in R if x.startswith('R03_')])
        rp = dict(base, RP_CameraModel=cm, RP_BoxOutputFile=f'R03_m{k}_<Frame>.vtk')
        write_tomo_conf(os.path.join(d, 'Arguments.conf'), cl, rp)
        out, t = run([R03], d, f'r03_m{k}.log', timeout=7200)
        e = r03_eval(os.path.join(d, f'R03_m{k}_0.vtk'), 'helix'); e['time_s'] = t
        R[f'R03_{tag}'] = e
        print(f'  R03 MART g0.1 10it {tag:44s}: Q(node grid) {e["Q_node"]:.4f}  Q(VTK coords) {e["Q_vtk"]:.4f}  {t:.0f} s')
    for tag, cm in [('RAYTRACE', 'RAYTRACE'), ('PINHOLE', f'MODELFILE {os.path.join(d, "Pinhole.conf")}'),
                    ('POLYNOMIAL planes descending (DaVis order)', f'MODELFILE {os.path.join(d, "PolyDescending.conf")}')]:
        q, t = recon(data, 'R04_MART_' + tag.split()[0], d, 'MART', 10, 1.0, 'helix', cam_list=cl, extra={'RP_CameraModel': cm, 'RP_PixelOrder': 'RASTER'})
        R[f'R04_{tag}'] = {'Q': q[-1]['Q'], 'time_s': t}
        print(f'  R04 MART g1 10it   {tag:44s}: Q {q[-1]["Q"]:.4f}  {t:.0f} s')
    # determinism: the same R03 run twice
    dd = fresh('C_R03_determinism')
    for c in range(4): shutil.copy(os.path.join(d, f'In_Camera_{c}_F0.pfm'), dd)
    vols = []
    for rep in range(2):
        write_tomo_conf(os.path.join(dd, 'Arguments.conf'), cl, dict(base, RP_CameraModel='RAYTRACE', RP_ReconstructionIterations=2, RP_BoxOutputFile=f'rep{rep}_<Frame>.vtk'))
        run([R03], dd, f'r03_rep{rep}.log', timeout=3600)
        vols.append(read_vtk(os.path.join(dd, f'rep{rep}_0.vtk'))[1]['EMISSION'].astype(np.float64))
    diff = np.abs(vols[0] - vols[1])
    R['R03_repeat'] = {'fraction_voxels_different': float((diff > 0).mean()), 'max_rel_diff': float(diff.max() / vols[0].max()),
                       'rms_rel_diff': float(np.sqrt((diff ** 2).mean()) / np.sqrt((vols[0] ** 2).mean()))}
    print(f'  R03 identical run twice: {100 * R["R03_repeat"]["fraction_voxels_different"]:.1f}% of voxels differ, '
          f'max diff {R["R03_repeat"]["max_rel_diff"]:.2e} of the max, rms {R["R03_repeat"]["rms_rel_diff"]:.2e}')
    for alg in ['MART', 'SMART']:
        v = []
        for rep in range(2):
            recon(data, f'R04_{alg}_rep{rep}', dd, alg, 2 if alg == 'MART' else 10, 1.0, 'helix', cam_list=cl)
            v.append(read_vtk(os.path.join(dd, f'R04_{alg}_rep{rep}_0.vtk'))[1]['EMISSION'].astype(np.float64))
        diff = np.abs(v[0] - v[1])
        R[f'R04_{alg}_repeat'] = {'fraction_voxels_different': float((diff > 0).mean()), 'max_rel_diff': float(diff.max() / v[0].max())}
        print(f'  R04 {alg} identical run twice: {100 * R[f"R04_{alg}_repeat"]["fraction_voxels_different"]:.1f}% of voxels differ, '
              f'max diff {R[f"R04_{alg}_repeat"]["max_rel_diff"]:.2e} of the max')
    results['C'] = R; save_results()


# ------------------------------------------------------------------------------------------- D: DaVis models
def test_D():
    print('== D: DaVis camera models (synthetic calibrations of the R18 cameras)')
    sys.path.insert(0, os.path.join(ROOT, 'tools'))
    from make_davis_calibration import axial_cameras
    R = {}
    for geom, half in [('standard', 55), ('axial', 85)]:
        cl = cams() if geom == 'standard' else axial_cameras(IMG)
        cal = os.path.join(RUNS, '_calib', geom)
        out, _ = run([sys.executable, os.path.join(ROOT, 'tools', 'make_davis_calibration.py'), cal, '--W', str(IMG),
                      '--half', str(half), '--cameras', geom], ROOT, 'calib.log')
        print(f'  [{geom} cameras] ' + '; '.join(out.strip().splitlines()))
        R[f'{geom}_calibration'] = out.strip().splitlines()
        pin = os.path.join(cal, 'PinholeCalibration_R18.conf'); poly = os.path.join(cal, 'PolynomialCalibration_R18.conf')
        models = [('RAYTRACE', 'RAYTRACE'), ('PINHOLE', f'MODELFILE {pin}'), ('POLYNOMIAL', f'MODELFILE {poly}')]
        if geom == 'standard':
            data = dataset('helix', 256)
        else:
            data = os.path.join(RUNS, '_data', f'helix256_{IMG}px_axial')
            if not os.path.exists(os.path.join(data, 'Render_Camera_3_F0.pfm')): render(cl, phantom('helix', 256), data)
        # (1) forward projection through each model vs the R18 render
        d = fresh(f'D_{geom}_forward')
        for tag, cm in models:
            out, t = tomo(cl, {'RP_Mode': 'FORWARD', 'RP_CameraModel': cm, 'RP_ForwardVolumeFile': phantom('helix', 256),
                               'RP_ForwardOutputFile': f'{tag}_Camera_<Camera>.pfm'}, d, f'forward_{tag}')
            errs = []
            for c in range(4):
                a = read_pfm(os.path.join(data, f'Render_Camera_{c}_F0.pfm')); b = read_pfm(os.path.join(d, f'{tag}_Camera_{c}.pfm'))
                errs.append((np.sqrt(np.mean((a - b) ** 2)) / a.max(), np.abs(a - b).max() / a.max()))
            diag = [l for l in out.splitlines() if 'curvature' in l or 'normalized polynomial domain' in l]
            R[f'{geom}_forward_{tag}'] = {'rms': float(np.sqrt(np.mean([e[0] ** 2 for e in errs]))), 'max': float(max(e[1] for e in errs)), 'diagnostics': diag}
            print(f'  forward {tag:10s} vs R18 render: rms {R[f"{geom}_forward_{tag}"]["rms"]:.2e}  max {R[f"{geom}_forward_{tag}"]["max"]:.2e}')
            for l in diag: print('     ' + l)
        # (2) reconstruction through each model; (3) sensitivity to a half-pixel convention error
        d = fresh(f'D_{geom}_recon')
        vols = {}
        for tag, cm in models + [('PINHOLE_offset0.5', f'MODELFILE {pin}'), ('POLYNOMIAL_offset0.5', f'MODELFILE {poly}')]:
            extra = {'RP_CameraModel': cm}
            if 'offset' in tag: extra['RP_PixelCenterOffset'] = 0.5
            q, t = recon(data, tag, d, 'SMART', 30, 1.0, 'helix', extra=extra, cam_list=cl)
            vols[tag] = read_vtk(os.path.join(d, f'{tag}_0.vtk'))[1]['EMISSION']
            R[f'{geom}_recon_{tag}'] = {'Q': q[-1]['Q'], 'NRMSE': q[-1]['NRMSE']}
        ref = vols['RAYTRACE']
        for tag in vols:
            r = R[f'{geom}_recon_{tag}']
            r['diff_vs_RAYTRACE'] = float(np.sqrt(((vols[tag] - ref) ** 2).sum() / (ref ** 2).sum()))
            print(f'  SMART 30 it, {tag:22s}: Q {r["Q"]:.4f}  NRMSE {r["NRMSE"]:.4f}  ||x - x_RAYTRACE||/||x_RAYTRACE|| = {r["diff_vs_RAYTRACE"]:.2e}')
    results['D'] = R; save_results()


def write_pfm(path, a):
    """PFM in the same orientation as CImg/R18 (bottom row first)."""
    a = np.flipud(np.asarray(a, np.float32))
    with open(path, 'wb') as f:
        f.write(f'Pf\n{a.shape[1]} {a.shape[0]}\n-1.0\n'.encode()); f.write(a.astype('<f4').tobytes())


if __name__ == '__main__':
    tests = sys.argv[1:] or ['P', 'Q', 'R', 'D', 'C', 'N']
    for t in ''.join(tests):
        globals()['test_' + t]()
