"""LoopPhase: phases saved by a closed loop (DataStore, ElectricField: amplitude, phase [nm]) as the static residual of a push-pull calibration:
each frame is held for 'update_interval' steps (one full push-pull sequence of all the modes), then the next one.
Pokes: commands of the calibration (poke_patterns), push then pull."""
import numpy as np
from astropy.io import fits
from specula.base_processing_obj import BaseProcessingObj, OutputDesc
from specula.data_objects.electric_field import ElectricField
from specula.data_objects.simul_params import SimulParams
from specula.processing_objects.base_generator import BaseGenerator


def poke_patterns(nmodes, n_phases, single, signs):
    """(n_phases, patterns per phase, nmodes) amplitudes [units of one single poke]: the first 'single' modes one at a time, then the others all
    together, 'signs' patterns of equal rms with orthogonal signs: shuffled rows of a Hadamard matrix, another set for every phase, so the
    crosstalk between modes averages out. All one at a time if that is not longer"""
    from scipy.linalg import hadamard
    if single + signs >= nmodes:
        return np.broadcast_to(np.eye(nmodes), (n_phases, nmodes, nmodes))
    m = nmodes - single
    rng, H = np.random.default_rng(1), hadamard(2 ** int(np.ceil(np.log2(m + 1))), dtype=np.int8)
    H = H[:, 1:m + 1] * rng.choice(np.array([-1, 1], np.int8), m)
    rows = np.concatenate([H[rng.permutation(len(H))] for _ in range(-(-n_phases * signs // len(H)))])[:n_phases * signs]
    out = np.zeros((n_phases, single + signs, nmodes), np.float32)
    out[:, np.arange(single), np.arange(single)] = 1
    out[:, single:, single:] = rows.reshape(n_phases, signs, m) / m ** 0.5
    return out


class Pokes(BaseGenerator):
    def __init__(self, nmodes: int, n_phases: int, single: int, signs: int, amp: float, target_device_idx: int = None, precision: int = None):
        """commands of poke_patterns, two steps each (+, -); amp: single poke [nm]"""
        super().__init__(output_size=nmodes, target_device_idx=target_device_idx, precision=precision)
        self.patterns = self.to_xp(poke_patterns(nmodes, n_phases, single, signs).reshape(-1, nmodes) * float(amp), dtype=self.dtype)

    def trigger_code(self):
        k, pull = divmod(self.iter_counter, 2)
        self.output.value[:] = -self.patterns[k] if pull else self.patterns[k]


class LoopPhase(BaseProcessingObj):
    def __init__(self, simul_params: SimulParams, filename: str, update_interval: int, source_dict: dict, frames: list = None,
                 target_device_idx: int = None, precision: int = None):
        super().__init__(target_device_idx=target_device_idx, precision=precision)
        self.cube = self.to_xp(np.ascontiguousarray(fits.getdata(filename)[slice(None) if frames is None else np.asarray(frames, int)]).astype(np.float32), dtype=self.dtype)
        n = simul_params.pixel_pupil
        if self.cube.shape[1:] != (2, n, n):
            raise ValueError(f'{filename}: frames of shape {self.cube.shape[1:]}, expected (2, {n}, {n})')
        self.update_interval, self.count = int(update_interval), 0
        self.ef = ElectricField(n, n, simul_params.pixel_pitch, S0=next(iter(source_dict.values())).phot_density(),
                                target_device_idx=self.target_device_idx, precision=self.precision)
        self.outputs['out_ef'] = self.ef

    @classmethod
    def input_names(cls):
        return {}

    @classmethod
    def output_names(cls):
        return {'out_ef': OutputDesc(ElectricField, 'Residual phase of the loop')}

    def trigger_code(self):
        i = self.count // self.update_interval
        if i >= len(self.cube):
            raise ValueError('LoopPhase: more steps than frames x update_interval')
        self.ef.A[:], self.ef.phaseInNm[:] = self.cube[i, 0], self.cube[i, 1]

    def post_trigger(self):
        super().post_trigger()
        self.count += 1
        self.ef.generation_time = self.current_time
