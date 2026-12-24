"""AtmoEvolution with the moving layers on a grid 'oversampling' times finer than the pupil grid: linear interpolation of the
shifted and rotated screens smooths the high spatial frequencies (40-60 cycles/pupil: -16 % rms on the 4.17 cm LBT grid,
2026-12-24), whatever r0 is. The output layers take one fine pixel every 'oversampling' (no average): the pupil grid, the influence
functions and the calibrations do not change. On-axis source at infinity only (no fov margin)."""
import copy
from specula.data_objects.layer import Layer
from specula.data_objects.simul_params import SimulParams
from specula.processing_objects.atmo_evolution import AtmoEvolution


class FineAtmoEvolution(AtmoEvolution):
    def __init__(self, simul_params: SimulParams, L0: float, heights: list, Cn2: list, oversampling: int = 2, screens_dir: str = "",
                 pixel_phasescreens: int = 8192, seed: int = 1, target_device_idx: int = None, precision: int = None):
        self.step = int(oversampling)
        fine = copy.copy(simul_params)
        fine.pixel_pupil, fine.pixel_pitch = simul_params.pixel_pupil * self.step, simul_params.pixel_pitch / self.step
        super().__init__(fine, L0=L0, heights=heights, Cn2=Cn2, data_dir=screens_dir, fov=0.0, pixel_phasescreens=pixel_phasescreens,
                         seed=seed, target_device_idx=target_device_idx, precision=precision)
        self.n_coarse = simul_params.pixel_pupil
        self.coarse_list = [Layer(self.n_coarse, self.n_coarse, simul_params.pixel_pitch, h, precision=self.precision,
                                  target_device_idx=self.target_device_idx) for h in heights]
        self.outputs['layer_list'] = self.coarse_list

    def trigger_code(self):
        super().trigger_code()
        for c, f in zip(self.coarse_list, self.layer_list):
            c.phaseInNm[:] = f.phaseInNm[::self.step, ::self.step][:self.n_coarse, :self.n_coarse]

    def post_trigger(self):
        super().post_trigger()
        for c in self.coarse_list:
            c.generation_time = self.current_time
