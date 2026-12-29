"""AtmoEvolution with the moving layers on a grid 'oversampling' times finer than the pupil grid: linear interpolation of the
shifted and rotated screens smooths the high spatial frequencies (40-60 cycles/pupil: -16 % rms on the 4.17 cm LBT grid,
2026-12-24), whatever r0 is. The output layers take one fine pixel every 'oversampling' (no average): the pupil grid, the influence
functions and the calibrations do not change. On-axis source at infinity only (no fov margin).
band_angles (wind directions [deg], one per layer): the screens are limited to the band of the pupil grid (square, in the pupil axes),
otherwise the fine pixels fold the power above its Nyquist frequency back below it (75-98 cycles/pupil: +23 % of the variance), and the
mean loss of the two linear interpolations, sqrt((2 + cos(2 pi f)) / 3) in amplitude each, is compensated.
margin [pupil pixels]: layers wider than the pupil by this much on every side (default 4). With 0 the rotation by the wind direction
takes edge pixels of the pupil from outside the window, where the phase is zero: up to ~1000 nm of error in the outer 0.5 px of the radius,
1.5" fitting of 350 ekarus modes 60 nm instead of 46. The standard AtmoEvolution has the same defect with fov = 0: keep fov > 0 in the yml.
Loops run before 2026-12-29 had margin 0 (e2e_sensitivity.py excepted): optical gains right within 0.3 %, total residuals too high."""
import copy
import warnings
import numpy as np
from specula.data_objects.layer import Layer
from specula.data_objects.simul_params import SimulParams
from specula.lib.phasescreen_manager import phasescreens_manager
from specula.processing_objects.atmo_evolution import AtmoEvolution, ATMO_WAVELENGTH


class FineAtmoEvolution(AtmoEvolution):
    def __init__(self, simul_params: SimulParams, L0: float, heights: list, Cn2: list, oversampling: int = 2, screens_dir: str = "",
                 pixel_phasescreens: int = 8192, seed: int = 1, band_angles: list = None, margin: int = 4, target_device_idx: int = None,
                 precision: int = None):
        self.step, self.band_angles, self.margin = int(oversampling), band_angles, int(margin)               # used by compute(), called by super().__init__
        fine = copy.copy(simul_params)
        fine.pixel_pupil, fine.pixel_pitch = (simul_params.pixel_pupil + 2 * self.margin) * self.step, simul_params.pixel_pitch / self.step
        with warnings.catch_warnings():
            if self.margin > 0:                                    # 'fine' already has the margin: the warning on fov = 0 does not apply
                warnings.filterwarnings('ignore', message='.*layers as wide as the pupil')
            super().__init__(fine, L0=L0, heights=heights, Cn2=Cn2, data_dir=screens_dir, fov=0.0, pixel_phasescreens=pixel_phasescreens,
                             seed=seed, target_device_idx=target_device_idx, precision=precision)
        self.n_coarse = simul_params.pixel_pupil
        self.coarse_list = [Layer(self.n_coarse, self.n_coarse, simul_params.pixel_pitch, h, precision=self.precision,
                                  target_device_idx=self.target_device_idx) for h in heights]
        self.outputs['layer_list'] = self.coarse_list

    def compute(self):
        """As AtmoEvolution (one L0: strips of one square screen), each layer from its own band-limited copy of the screen."""
        if self.band_angles is None:
            return super().compute()
        xp, n, size = self.xp, int(max(self.pixel_layer)), self.pixel_square_phasescreens
        if len(np.unique(self.L0)) != 1 or size // n < self.n_phasescreens or len(self.band_angles) != self.n_phasescreens:
            raise ValueError('band_angles: one L0, one angle per layer and all the layers in one square screen')
        square = self.to_xp(phasescreens_manager(np.atleast_1d(self.L0)[:1], size, self.pixel_pitch, self.data_dir, seed=self.seed + xp.arange(1),
                                                 precision=self.precision, xp=xp)[0], dtype=self.dtype)
        f0, f1 = xp.fft.fftfreq(size)[:, None], xp.fft.rfftfreq(size)[None]        # [cycles / fine pixel], axis 1: wind
        gain = lambda f: (2 + xp.cos(2 * np.pi * f)) / 3                           # mean power kept by a linear interpolation
        comp = 1 / xp.sqrt(gain(f0) * gain(f1) ** 2)                               # axis 1: window and rotation, axis 0: rotation only
        self.phasescreens = []
        for i, angle in enumerate(self.band_angles):
            z = xp.fft.rfft2(xp.flip(square, axis=1) if i % 2 else square)
            a, b = np.cos(np.radians(angle)), np.sin(np.radians(angle))            # pupil frequencies: A^T f, A of _rotation_matrix
            band = (abs(a * f0 - b * f1) < 0.5 / self.step) & (abs(b * f0 + a * f1) < 0.5 / self.step)
            p = xp.fft.irfft2(z * (band * comp).astype(self.dtype), s=(size, size))[i * n:(i + 1) * n]
            p = (p - p.mean()) * np.sqrt(self.Cn2[i]) * ATMO_WAVELENGTH / (2 * np.pi)
            self.phasescreens.append(xp.ascontiguousarray(xp.concatenate([p, p[:, :n + 2]], axis=1).astype(self.dtype)))
        self.phasescreens_sizes_array = np.full(self.n_phasescreens, size)

    def trigger_code(self):
        super().trigger_code()
        for c, f in zip(self.coarse_list, self.layer_list):
            crop = slice(self.margin, self.margin + self.n_coarse)
            c.phaseInNm[:] = f.phaseInNm[::self.step, ::self.step][crop, crop]

    def post_trigger(self):
        super().post_trigger()
        for c in self.coarse_list:
            c.generation_time = self.current_time
