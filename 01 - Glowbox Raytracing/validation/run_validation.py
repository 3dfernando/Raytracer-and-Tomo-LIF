"""Validation suite for CUDA_Raytracer_R18 (and comparison against the original R17).

Run from anywhere:  python validation/run_validation.py [test letters, e.g. ABC]   (default: all)
Outputs: validation/runs/<test>/..., validation/figures/*.png, validation/results.json, validation/VALIDATION.md

Every test compares the renderer against an analytic (or high-accuracy numerical) line integral computed
independently in tools/glowbox.py. Validation cameras are pinhole (f/1e6, 1 ray) unless stated otherwise.
"""
import os, sys, json, shutil, subprocess, time
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'tools'))
from glowbox import *          # noqa
from vtkio import write_vtk, read_vtk

R18 = os.path.join(ROOT, 'CudaRaytracer18.exe')
R17 = os.path.join(HERE, '_bin', 'CudaRaytracer17.exe')
GT_FILE = os.path.join(os.path.dirname(ROOT), '01 - Original Glowbox Raytracing', '00 - Ground Truth.vtk')
RUNS = os.path.join(HERE, 'runs'); FIGS = os.path.join(HERE, 'figures')
os.makedirs(RUNS, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
RESULTS_FILE = os.path.join(HERE, 'results.json')
results = json.load(open(RESULTS_FILE)) if os.path.exists(RESULTS_FILE) else {}


def fresh(name):
    d = os.path.join(RUNS, name)
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):  # empty the folder (the folder itself may be in use, e.g. as a shell's cwd)
        p = os.path.join(d, f)
        shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
    return d


def run(exe, conf, cwd, timeout=900):
    """Runs a renderer. R17 only reads 'Arguments.conf' from its working directory."""
    t = time.time()
    if exe == R17:
        shutil.copy(os.path.join(cwd, conf), os.path.join(cwd, 'Arguments.conf'))
        args = [exe]
    else:
        args = [exe, conf]
    try:
        p = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        out, rc, to = p.stdout, p.returncode, False
    except subprocess.TimeoutExpired as e:
        out, rc, to = (e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or '')), None, True
    with open(os.path.join(cwd, os.path.basename(exe) + '.log'), 'w') as f:
        f.write(out)
    return {'stdout': out, 'returncode': rc, 'timeout': to, 'seconds': time.time() - t}


def r17_image(cwd, cam, frame=0):
    from PIL import Image
    a = np.asarray(Image.open(os.path.join(cwd, f'Render_Frame_{frame}_Camera_{cam}_IOR_1.0000.bmp')).convert('L'), float)
    return a


def fit_scale(img, ref):
    """R17 normalizes every image to 0..255, so it is compared after a least-squares gain."""
    a = (img * ref).sum() / max((img * img).sum(), 1e-300)
    return a * img


def err(img, ref):
    m = np.abs(ref).max()
    return {'max_rel': float(np.abs(img - ref).max() / m), 'rms_rel': float(np.sqrt(np.mean((img - ref) ** 2)) / m)}


def box_bounds(size, centre):
    size = np.asarray(size, float); centre = np.asarray(centre, float)
    return centre - size / 2, centre + size / 2


def write_box_vtk(path, N, size, centre, E, with_ior=True):
    x = cell_centres(N[0], size[0], centre[0]); y = cell_centres(N[1], size[1], centre[1]); z = cell_centres(N[2], size[2], centre[2])
    f = {'EMISSION': np.asarray(E, np.float32)}
    if with_ior: f['IOR'] = np.zeros_like(f['EMISSION'])  # R17 cannot read emission-only files
    write_vtk(path, x, y, z, f)
    return x, y, z


# ============================================================================================ A: uniform box
def test_A():
    """Uniform emission = 1: the image is exactly the chord length through the box."""
    out = {}
    cams = standard_cameras(W=512, H=512)
    cases = {
        'cube_centred': dict(N=(64, 64, 64), size=(0.1, 0.1, 0.1), centre=(0, 0, 0)),
        'rect_offset': dict(N=(80, 60, 50), size=(0.08, 0.06, 0.05), centre=(0.01, -0.005, 0.008)),
    }
    for name, c in cases.items():
        d = fresh(f'A_{name}')
        write_box_vtk(os.path.join(d, 'box.vtk'), c['N'], c['size'], c['centre'], np.ones(c['N'][::-1]))
        bmin, bmax = box_bounds(c['size'], c['centre'])
        write_conf(os.path.join(d, 'r18.conf'), cams, 'box.vtk')                       # geometry from VTK coordinates
        write_conf(os.path.join(d, 'r17.conf'), cams, 'box.vtk', box_size=c['size'])    # R17 has no origin
        run(R18, 'r18.conf', d); r17 = run(R17, 'r17.conf', d)
        e18, e17 = [], []
        for i, cam in enumerate(cams):
            o, dd = cam.chief_rays(); ref = uniform_projection(o, dd, bmin, bmax)
            e18.append(err(read_pfm(os.path.join(d, f'Render_Camera_{i}_F0.pfm')), ref))
            e17.append(err(fit_scale(r17_image(d, i), ref), ref))
            if i == 0:
                img18 = read_pfm(os.path.join(d, f'Render_Camera_{i}_F0.pfm')); img17 = fit_scale(r17_image(d, i), ref); ref0 = ref
        out[name] = {'R18': e18, 'R17': e17, 'r17_seconds': r17['seconds']}
        fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
        for a_, im, t in zip(ax, [ref0, img18, (img18 - ref0) / ref0.max(), (img17 - ref0) / ref0.max()],
                             ['analytic chord length [m]', 'R18 [m]', 'R18 - analytic (rel.)', 'R17 (gain-fitted) - analytic (rel.)']):
            p = a_.imshow(im, cmap='viridis' if 'rel' not in t else 'RdBu_r'); a_.set_title(t); plt.colorbar(p, ax=a_)
        fig.suptitle(f'Test A ({name}): uniform box, camera 0'); plt.tight_layout(); plt.savefig(os.path.join(FIGS, f'A_{name}.png'), dpi=70); plt.close()
    return out


# ============================================================================================ B: Gaussian blobs
BLOBS = [(0.000, 0.000, 0.000, 0.004, 1.0), (0.020, 0.010, -0.015, 0.003, 0.7), (-0.015, -0.020, 0.018, 0.002, 1.5)]


def test_B():
    """Sum of Gaussians: analytic line integral (erf on the chord). Convergence with grid resolution,
    hardware vs software interpolation, and comparison with R17."""
    out = {'R18': {}, 'R17': {}, 'half_voxel_shift_reference': {}}
    cams = standard_cameras(W=512, H=512)
    size = (0.1, 0.1, 0.1); centre = (0, 0, 0); bmin, bmax = box_bounds(size, centre)
    refs = [gaussian_projection(*cam.chief_rays(), bmin, bmax, BLOBS) for cam in cams]
    for N in (64, 128, 256):
        d = fresh(f'B_N{N}')
        x = cell_centres(N, 0.1, 0)
        write_box_vtk(os.path.join(d, 'blobs.vtk'), (N, N, N), size, centre, gaussian_field(x, x, x, BLOBS))
        for filt in ('HARDWARE', 'SOFTWARE'):
            write_conf(os.path.join(d, f'{filt}.conf'), cams, 'blobs.vtk', extra=[f'RP_TextureFiltering {filt}', f'RP_OutputFileName {filt}/Render_Camera_<Camera>_F<Frame>'])
            run(R18, f'{filt}.conf', d)
            out['R18'][f'N{N}_{filt}'] = [err(read_pfm(os.path.join(d, filt, f'Render_Camera_{i}_F0.pfm')), refs[i]) for i in range(len(cams))]
        write_conf(os.path.join(d, 'r17.conf'), cams, 'blobs.vtk', box_size=size)
        run(R17, 'r17.conf', d)
        out['R17'][f'N{N}'] = [err(fit_scale(r17_image(d, i), refs[i]), refs[i]) for i in range(len(cams))]
        # What a half-voxel misplacement of the grid (node- vs cell-centred mix-up) would do:
        dx = 0.1 / N / 2
        shifted = [(b[0] + dx, b[1] + dx, b[2] + dx, b[3], b[4]) for b in BLOBS]
        out['half_voxel_shift_reference'][f'N{N}'] = [err(gaussian_projection(*cam.chief_rays(), bmin, bmax, shifted), refs[i]) for i, cam in enumerate(cams)]
        if N == 128:
            img = read_pfm(os.path.join(d, 'SOFTWARE', 'Render_Camera_0_F0.pfm'))
            fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
            for a_, im, t in zip(ax, [refs[0], img, (img - refs[0]) / refs[0].max()], ['analytic', 'R18 (N=128, SOFTWARE)', 'R18 - analytic (rel.)']):
                p = a_.imshow(im, cmap='viridis' if 'rel' not in t else 'RdBu_r'); a_.set_title(t); plt.colorbar(p, ax=a_)
            plt.tight_layout(); plt.savefig(os.path.join(FIGS, 'B_blobs_N128.png'), dpi=70); plt.close()
    # Convergence plot
    Ns = [64, 128, 256]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for key, lab in [('HARDWARE', 'R18 hardware filtering'), ('SOFTWARE', 'R18 software trilinear')]:
        ax.loglog(Ns, [np.mean([e['rms_rel'] for e in out['R18'][f'N{N}_{key}']]) for N in Ns], 'o-', label=lab)
    ax.loglog(Ns, [np.mean([e['rms_rel'] for e in out['R17'][f'N{N}']]) for N in Ns], 's--', label='R17 (gain-fitted)')
    ax.loglog(Ns, [np.mean([e['rms_rel'] for e in out['half_voxel_shift_reference'][f'N{N}']]) for N in Ns], 'k:', label='error caused by a half-voxel shift')
    ax.loglog(Ns, [2e-2 * (64 / N) ** 2 for N in Ns], color='gray', lw=0.8, label='slope -2')
    ax.set_xlabel('voxels per side'); ax.set_ylabel('rms error / max'); ax.legend(fontsize=8); ax.set_title('Test B: Gaussian blobs, convergence')
    plt.tight_layout(); plt.savefig(os.path.join(FIGS, 'B_convergence.png'), dpi=80); plt.close()
    return out


# ============================================================================================ C: helix phantom
def test_C():
    """Helix phantom (analytic form of '00 - Ground Truth.vtk'). Reference: Gauss-Legendre quadrature of the
    analytic field along every 4th pixel's ray. Renders (i) a cell-centred re-sampling of the analytic field and
    (ii) the user's ground-truth file (emission-only), compared with the analytic reference and with the reference
    shifted by half a voxel (the ground-truth file was sampled at x - d/2)."""
    out = {}
    cams = standard_cameras(W=1024, H=1024)
    N = 256; size = (0.1,) * 3; bmin, bmax = box_bounds(size, (0, 0, 0)); dvox = 0.1 / N
    d = fresh('C_helix')
    x = cell_centres(N, 0.1, 0)
    write_vtk(os.path.join(d, 'helix_cellcentred.vtk'), x, x, x, {'EMISSION': helix_field(x, x, x).astype(np.float32)})
    for tag, vtk in [('analytic_resampled', 'helix_cellcentred.vtk'), ('user_ground_truth', GT_FILE)]:
        write_conf(os.path.join(d, f'{tag}.conf'), cams, vtk, extra=['RP_TextureFiltering SOFTWARE', f'RP_OutputFileName {tag}/Render_Camera_<Camera>_F<Frame>'])
        run(R18, f'{tag}.conf', d)
    step = 4
    shift_fn = lambda X, Y, Z: helix_field_xyz(X - dvox / 2, Y - dvox / 2, Z - dvox / 2)
    for i, cam in enumerate(cams):
        o, dd = cam.chief_rays(step)
        ref = numeric_projection(helix_field_xyz, o, dd, bmin, bmax, n=1000)
        ref_s = numeric_projection(shift_fn, o, dd, bmin, bmax, n=1000)
        imgA = read_pfm(os.path.join(d, 'analytic_resampled', f'Render_Camera_{i}_F0.pfm'))[::step, ::step]
        imgG = read_pfm(os.path.join(d, 'user_ground_truth', f'Render_Camera_{i}_F0.pfm'))[::step, ::step]
        out[f'cam{i}'] = {'resampled_vs_analytic': err(imgA, ref), 'groundtruth_vs_analytic': err(imgG, ref),
                          'groundtruth_vs_analytic_shifted_half_voxel': err(imgG, ref_s)}
        if i == 0:
            fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
            for a_, im, t in zip(ax, [ref, imgA, (imgA - ref) / ref.max(), (imgG - ref) / ref.max()],
                                 ['analytic line integral (quadrature)', 'R18, cell-centred resampling', 'R18 resampled - analytic (rel.)', 'R18 on user GT file - analytic (rel.)']):
                p = a_.imshow(im, cmap='viridis' if 'rel' not in t else 'RdBu_r'); a_.set_title(t, fontsize=10); plt.colorbar(p, ax=a_)
            plt.tight_layout(); plt.savefig(os.path.join(FIGS, 'C_helix.png'), dpi=70); plt.close()
    return out


# ============================================================================================ D: lens sampling noise
def test_D():
    """Defocused render (f/2.8) with 4 rays/pixel minus a 1024-ray reference. With per-pixel RNG streams the
    noise must be spatially white; R17's shared 8x8 RNG states produce a periodic (8-pixel) pattern."""
    cam = Camera([1.3225 * np.cos(0.4), 1.3225 * np.sin(0.4), 0.3], W=256, H=256, fnumber=2.8)
    d = fresh('D_noise')
    N = 128; x = cell_centres(N, 0.1, 0)
    write_box_vtk(os.path.join(d, 'blobs.vtk'), (N, N, N), (0.1,) * 3, (0, 0, 0), gaussian_field(x, x, x, BLOBS))
    for rays in (4, 1024):
        write_conf(os.path.join(d, f'r18_{rays}.conf'), [cam], 'blobs.vtk', rays=rays, extra=[f'RP_OutputFileName r18_{rays}/Render_Camera_<Camera>_F<Frame>', 'RP_TileSize 64'])
        run(R18, f'r18_{rays}.conf', d)
    write_conf(os.path.join(d, 'r17_4.conf'), [cam], 'blobs.vtk', rays=4, box_size=(0.1,) * 3)
    run(R17, 'r17_4.conf', d)
    ref = read_pfm(os.path.join(d, 'r18_1024', 'Render_Camera_0_F0.pfm'))
    n18 = read_pfm(os.path.join(d, 'r18_4', 'Render_Camera_0_F0.pfm')) - ref
    n17 = fit_scale(r17_image(d, 0), ref) - ref

    def periodicity(n):
        m = ref > 0.05 * ref.max()                       # only where there is signal
        nn = np.where(m, n, 0.0)
        F = np.abs(np.fft.fft2(nn)) ** 2
        ac = np.real(np.fft.ifft2(F)); ac /= ac[0, 0]
        return {'autocorr_lag8_x': float(ac[0, 8]), 'autocorr_lag8_y': float(ac[8, 0]), 'autocorr_lag8_xy': float(ac[8, 8]),
                'autocorr_lag5_x': float(ac[0, 5]), 'autocorr_lag5_y': float(ac[5, 0]),
                'noise_rms_rel': float(np.sqrt((n[m] ** 2).mean()) / ref.max())}, ac
    p18, ac18 = periodicity(n18); p17, ac17 = periodicity(n17)
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.5))
    lim = np.abs(n18).max()
    for a_, im, t in zip(ax, [n17, n18], ['R17 noise (4 rays - reference)', 'R18 noise (4 rays - reference)']):
        p = a_.imshow(im, cmap='RdBu_r', vmin=-lim, vmax=lim); a_.set_title(t); plt.colorbar(p, ax=a_)
    for a_, ac, t in zip(ax[2:], [ac17, ac18], ['R17 noise autocorrelation', 'R18 noise autocorrelation']):
        p = a_.imshow(np.fft.fftshift(ac)[128 - 24:128 + 25, 128 - 24:128 + 25], cmap='RdBu_r', vmin=-0.5, vmax=0.5, extent=[-24.5, 24.5, 24.5, -24.5]); a_.set_title(t + ' (lag, px)'); plt.colorbar(p, ax=a_)
    plt.tight_layout(); plt.savefig(os.path.join(FIGS, 'D_noise.png'), dpi=70); plt.close()
    # Run-to-run reproducibility: the R17 RNG states are shared and raced on by all blocks, so the output of
    # identical runs differs; R18 must be bit-identical.
    first17 = r17_image(d, 0); run(R17, 'r17_4.conf', d); second17 = r17_image(d, 0)
    first18 = read_pfm(os.path.join(d, 'r18_4', 'Render_Camera_0_F0.pfm')); run(R18, 'r18_4.conf', d)
    second18 = read_pfm(os.path.join(d, 'r18_4', 'Render_Camera_0_F0.pfm'))
    p17['rerun_fraction_pixels_changed'] = float((first17 != second17).mean())
    p17['rerun_max_change_of_255'] = float(np.abs(first17 - second17).max())
    p18['rerun_bit_identical'] = bool(np.array_equal(first18, second18))
    return {'R18': p18, 'R17': p17}


# ============================================================================================ E: refraction
def test_E():
    """Linear index field n = 1 + s*y/0.05 deflects rays towards +y. A small Gaussian at depth z=-0.03 is imaged by a
    camera on the +z axis (also exercises the degenerate-rotation fix). The predicted image position comes from
    integrating Sharma's ray equations (dR/dt = T, dT/dt = n grad n, T(0) = n dir) with scipy to 1e-12 tolerance."""
    out = {}
    cam = Camera([0, 0, 1.3225], W=512, H=512)
    d = fresh('E_refraction')
    N = 128; x = cell_centres(N, 0.1, 0)
    blob = [(0.0, 0.0, -0.03, 0.0015, 1.0)]
    Z, Y, X = np.meshgrid(x, x, x, indexing='ij')
    write_vtk(os.path.join(d, 'refr.vtk'), x, x, x, {'EMISSION': gaussian_field(x, x, x, blob).astype(np.float32), 'IOR': (Y / 0.05).astype(np.float32)})
    scales = [0.0, 0.005, 0.01]
    for integ in ('EULER', 'RK4'):
        write_conf(os.path.join(d, f'{integ}.conf'), [cam], 'refr.vtk', ior=scales,
                   extra=[f'RP_RefractionIntegrator {integ}', 'RP_TextureFiltering SOFTWARE', f'RP_OutputFileName {integ}/Render_Camera_<Camera>_F<Frame>_IOR<IOR>'])
        run(R18, f'{integ}.conf', d)

    R = cam.rotation(); o = cam.sensor_pos - R[:, 2] * cam.lens_z

    def ray_dir(py, px=255.5):
        X1 = ((px + 0.5) / cam.W - 0.5) * cam.sw; Y1 = ((py + 0.5) / cam.H - 0.5) * cam.sh
        v = -(R @ np.array([-X1 / cam.lens_z, -Y1 / cam.lens_z, 1.0])); return v / np.linalg.norm(v)

    def y_at_blob(py, s):
        dv = ray_dir(py); t0 = (0.05 - o[2]) / dv[2]; p0 = o + t0 * dv
        n = lambda p: 1 + s * p[1] / 0.05
        f = lambda t, u: np.concatenate([u[3:], n(u[:3]) * np.array([0, s / 0.05, 0])])
        ev = lambda t, u: u[2] + 0.03; ev.terminal = True
        sol = solve_ivp(f, [0, 1], np.concatenate([p0, n(p0) * dv]), events=ev, rtol=1e-12, atol=1e-15)
        return sol.y_events[0][0][1]

    for s in scales:
        py_pred = brentq(lambda py: y_at_blob(py, s), 100, 400)
        row = {'predicted_row': py_pred}
        for integ in ('EULER', 'RK4'):
            img = read_pfm(os.path.join(d, integ, f'Render_Camera_0_F0_IOR{1 + s:.4f}.pfm'))
            m = img > 0.02 * img.max()
            w = np.where(m, img, 0); rows = np.arange(img.shape[0])[:, None]
            row[f'{integ}_centroid_row'] = float((w * rows).sum() / w.sum())
            row[f'{integ}_error_px'] = row[f'{integ}_centroid_row'] - py_pred
        out[f's={s}'] = row
    return out


# ============================================================================================ F: robustness / regressions
def test_F():
    out = {}
    cams = standard_cameras(W=256, H=256)
    d = fresh('F_robustness')
    N = 64; x = cell_centres(N, 0.1, 0)
    write_vtk(os.path.join(d, 'emission_only.vtk'), x, x, x, {'EMISSION': np.ones((N, N, N), np.float32)})
    write_box_vtk(os.path.join(d, 'both.vtk'), (N,) * 3, (0.1,) * 3, (0, 0, 0), np.ones((N,) * 3))
    bmin, bmax = box_bounds((0.1,) * 3, (0, 0, 0))
    ref0 = uniform_projection(*cams[0].chief_rays(), bmin, bmax)

    # F1: emission-only VTK file
    write_conf(os.path.join(d, 'f1.conf'), cams[:1], 'emission_only.vtk', box_size=(0.1,) * 3, extra=['RP_OutputFileName f1_r18/img_<Camera>'])
    r = run(R18, 'f1.conf', d)
    out['emission_only_R18'] = {'ok': r['returncode'] == 0, 'error': err(read_pfm(os.path.join(d, 'f1_r18', 'img_0.pfm')), ref0)}
    r = run(R17, 'f1.conf', d, timeout=60)
    out['emission_only_R17'] = {'timed_out_after_60s': r['timeout'], 'returncode': r['returncode']}

    # F2: CRLF config with comments, tabs, blank lines and double spaces
    write_conf(os.path.join(d, 'f2_raw.conf'), cams[:1], 'both.vtk', box_size=(0.1,) * 3, extra=['RP_OutputFileName f2_r18/img_<Camera>'])
    txt = open(os.path.join(d, 'f2_raw.conf')).read().splitlines()
    txt = ['// Comment line', '# another comment'] + [l.replace(' ', '\t', 1) + '   // trailing comment' if l.startswith('RP_') else l.replace(' ', '  ') for l in txt]
    open(os.path.join(d, 'f2.conf'), 'w', newline='').write('\r\n'.join(txt) + '\r\n')
    r = run(R18, 'f2.conf', d)
    out['crlf_comments_R18'] = {'ok': r['returncode'] == 0, 'error': err(read_pfm(os.path.join(d, 'f2_r18', 'img_0.pfm')), ref0)}

    # F3: no RP_IORScale line
    write_conf(os.path.join(d, 'f3.conf'), cams[:1], 'both.vtk', box_size=(0.1,) * 3, extra=['RP_OutputFileName f3_r18/img_<Camera>'])
    lines = [l for l in open(os.path.join(d, 'f3.conf')).read().splitlines() if not l.startswith('RP_IORScale')]
    open(os.path.join(d, 'f3.conf'), 'w').write('\n'.join(lines) + '\n')
    for f in os.listdir(d):
        if f.startswith('Render_Frame'): os.remove(os.path.join(d, f))
    run(R18, 'f3.conf', d); run(R17, 'f3.conf', d)
    out['no_IORScale_line'] = {'R18_image_written': os.path.exists(os.path.join(d, 'f3_r18', 'img_0.pfm')),
                               'R17_images_written': len([f for f in os.listdir(d) if f.startswith('Render_Frame')])}

    # F4: camera exactly on the z axis
    zcam = [Camera([0, 0, 1.3225], W=256, H=256)]
    write_conf(os.path.join(d, 'f4.conf'), zcam, 'both.vtk', box_size=(0.1,) * 3, extra=['RP_OutputFileName f4_r18/img_<Camera>'])
    run(R18, 'f4.conf', d); run(R17, 'f4.conf', d)
    refz = uniform_projection(*zcam[0].chief_rays(), bmin, bmax)
    i17 = r17_image(d, 0)
    out['camera_on_z_axis'] = {'R18_error': err(read_pfm(os.path.join(d, 'f4_r18', 'img_0.pfm')), refz),
                               'R17_image_max': float(i17.max()), 'R17_image_mean': float(i17.mean())}

    # F5: batch rendering of 3 frames (GPU memory must not grow) and <Frame> pattern in any case
    for k in (3, 7, 12):
        write_box_vtk(os.path.join(d, f'frame{k}.vtk'), (128,) * 3, (0.1,) * 3, (0, 0, 0), np.ones((128,) * 3) * k)
    write_conf(os.path.join(d, 'f5.conf'), cams[:2], 'frame<Frame>.vtk', box_size=(0.1,) * 3, extra=['RP_OutputFileName f5_r18/Render_Camera_<Camera>_F<Frame>'])
    r = run(R18, 'f5.conf', d)
    mem = [float(l.split(':')[1].split('MB')[0]) for l in r['stdout'].splitlines() if l.startswith('GPU memory free')]
    frames_ok = all(abs(read_pfm(os.path.join(d, 'f5_r18', f'Render_Camera_0_F{k}.pfm')).max() - k * ref0.max()) < 1e-5 * k for k in (3, 7, 12))
    out['batch_frames'] = {'free_MB_after_each_frame': mem, 'frame_values_correct': frames_ok}
    return out


# ============================================================================================ G: timing
def test_G():
    """Timing on the helix (256^3, 4 cameras of 1024^2). R17 is run with 10 rays/pixel (single untiled kernel per
    camera; more rays risk the Windows watchdog)."""
    out = {}
    d = fresh('G_timing')
    cams = standard_cameras(W=1024, H=1024, fnumber=100)
    N = 256; x = cell_centres(N, 0.1, 0)
    write_box_vtk(os.path.join(d, 'helix.vtk'), (N,) * 3, (0.1,) * 3, (0, 0, 0), helix_field(x, x, x))
    for rays in (10, 100):
        write_conf(os.path.join(d, f'r18_{rays}.conf'), cams, 'helix.vtk', rays=rays, extra=[f'RP_OutputFileName r18_{rays}/Render_Camera_<Camera>_F<Frame>'])
        r = run(R18, f'r18_{rays}.conf', d)
        out[f'R18_{rays}rays_default_ms_per_camera'] = [float(l.split('time:')[1].split('ms')[0]) for l in r['stdout'].splitlines() if 'GPU time' in l]
    for filt in ('HARDWARE', 'SOFTWARE'):
        write_conf(os.path.join(d, f'r18_10_{filt}.conf'), cams, 'helix.vtk', rays=10, extra=[f'RP_TextureFiltering {filt}', f'RP_OutputFileName r18_10_{filt}/Render_Camera_<Camera>_F<Frame>'])
        r = run(R18, f'r18_10_{filt}.conf', d)
        out[f'R18_10rays_{filt}_ms_per_camera'] = [float(l.split('time:')[1].split('ms')[0]) for l in r['stdout'].splitlines() if 'GPU time' in l]
    write_conf(os.path.join(d, 'r17_10.conf'), cams, 'helix.vtk', rays=10, box_size=(0.1,) * 3)
    r = run(R17, 'r17_10.conf', d)
    t = [float(l.split(':')[1].split('s')[0]) for l in r['stdout'].splitlines() if 'Raytracer - GPU Time' in l]
    out['R17_10rays_cumulative_clock_s'] = t  # R17 prints a cumulative wall clock since the texture upload
    return out


TESTS = {'A': test_A, 'B': test_B, 'C': test_C, 'D': test_D, 'E': test_E, 'F': test_F, 'G': test_G}
if __name__ == '__main__':
    sel = sys.argv[1] if len(sys.argv) > 1 else ''.join(TESTS)
    for k in sel:
        t = time.time(); print(f'=== Test {k} ===', flush=True)
        results[k] = TESTS[k]()
        print(json.dumps(results[k], indent=1)[:3000], f'\n({time.time() - t:.0f} s)', flush=True)
        json.dump(results, open(RESULTS_FILE, 'w'), indent=1)
