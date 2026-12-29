"""Turbulence that a deformable mirror can make: the layers of FineAtmoEvolution summed (on-axis source at infinity) and projected, least squares on
the pupil, on all the actuators of the DM. Nothing above the DM band is left: daytime calibration, turbulence injected with the DM."""
import numpy as np
from astropy.io import fits
from specula.data_objects.simul_params import SimulParams
from fine_atmo import FineAtmoEvolution


class DMAtmoEvolution(FineAtmoEvolution):
    def __init__(self, simul_params: SimulParams, L0: float, heights: list, Cn2: list, ifunc_file: str, oversampling: int = 2, screens_dir: str = "",
                 pixel_phasescreens: int = 8192, seed: int = 1, band_angles: list = None, margin: int = 4, target_device_idx: int = None,
                 precision: int = None):
        super().__init__(simul_params, L0=L0, heights=heights, Cn2=Cn2, oversampling=oversampling, screens_dir=screens_dir, pixel_phasescreens=pixel_phasescreens,
                         seed=seed, band_angles=band_angles, margin=margin, target_device_idx=target_device_idx, precision=precision)
        with fits.open(ifunc_file) as h:
            pup, F = h[2].data.astype(bool), h[1].data.astype(float)
        F = F if F.shape[0] == pup.sum() else F.T                                  # (pupil pixels, actuators)
        F = F - F.mean(0)
        self.basis = self.to_xp(np.linalg.svd(F, full_matrices=False)[0].astype(np.float32), dtype=self.dtype)
        self.idx = self.to_xp(np.flatnonzero(pup))

    def trigger_code(self):
        super().trigger_code()
        total = sum(c.phaseInNm for c in self.coarse_list).ravel()[self.idx]
        flat = self.xp.zeros(self.n_coarse ** 2, dtype=self.dtype)
        flat[self.idx] = self.basis @ (self.basis.T @ (total - total.mean()))
        for c in self.coarse_list[1:]:
            c.phaseInNm[:] = 0
        self.coarse_list[0].phaseInNm[:] = flat.reshape(self.n_coarse, self.n_coarse)
