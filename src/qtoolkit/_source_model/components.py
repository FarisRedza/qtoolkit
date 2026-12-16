import typing
import dataclasses
import math

import numpy as np


@dataclasses.dataclass
class Detector:
    """
    Parameters
    ----------
    efficiency : float
    dark_count_rate : float
        cps
    jitter : float
        FWHM, seconds
    dead_time : float
        seconds
    """
    efficiency: float
    dark_count_rate: float
    jitter: float
    dead_time: float


@dataclasses.dataclass
class BB84Stage:
    detector_tt: typing.Optional[Detector] = None
    detector_tr: typing.Optional[Detector] = None
    detector_rt: typing.Optional[Detector] = None
    detector_rr: typing.Optional[Detector] = None

    beam_splitter: bool = True
    polarising_beam_splitter: bool = True

    @property
    def detectors(self) -> dict[str, Detector]:
        """Return all monitored detectors."""

        detectors = {
            'tt': self.detector_tt,
            'tr': self.detector_tr,
            'rt': self.detector_rt,
            'rr': self.detector_rr,
        }

        return {
            name: detector
            for name, detector in detectors.items()
            if detector is not None
        }

    @property
    def number_of_detectors(self) -> int:
        """Return the number of monitored detectors."""

        return len(self.detectors)

    @property
    def measurement_operators(self) -> dict[str, np.ndarray]:
        """Return the measurement operators for all optical outputs."""

        identity = np.eye(2, dtype=complex)

        horizontal = np.array([1, 0], dtype=complex)
        vertical = np.array([0, 1], dtype=complex)

        diagonal = (horizontal + vertical) / math.sqrt(2)
        antidiagonal = (horizontal - vertical) / math.sqrt(2)

        projector_h = np.outer(horizontal, horizontal.conj())
        projector_v = np.outer(vertical, vertical.conj())
        projector_d = np.outer(diagonal, diagonal.conj())
        projector_a = np.outer(antidiagonal, antidiagonal.conj())

        if self.beam_splitter:
            if not self.polarising_beam_splitter:
                raise ValueError(
                    'Unsupported beam-splitter configuration.'
                )

            operators = {
                'tt': 0.5 * projector_h,
                'tr': 0.5 * projector_v,
                'rt': 0.5 * projector_d,
                'rr': 0.5 * projector_a,
            }

        elif self.polarising_beam_splitter:
            operators = {
                'tt': projector_h,
                'tr': projector_v,
            }

        else:
            operators = {
                'tt': identity,
            }

        invalid = self.detectors.keys() - operators.keys()

        if invalid:
            raise ValueError(
                f'Invalid detector configuration: {invalid}'
            )

        return operators

    @property
    def routing_probabilities(self) -> dict[str, float]:
        """Calculate routing probabilities for unpolarised light."""

        return {
            name: float(np.trace(operator).real / 2)
            for name, operator in self.measurement_operators.items()
        }

    @property
    def monitored_fraction(self) -> float:
        """Calculate the nominal monitored fraction."""

        probabilities = self.routing_probabilities

        return sum(
            probabilities[name]
            for name in self.detectors
        )

    @property
    def dark_count_rate(self) -> float:
        """Calculate the total nominal dark count rate."""

        return sum(
            detector.dark_count_rate
            for detector in self.detectors.values()
        )

    @property
    def monitored_efficiency(self) -> float:
        """Calculate the nominal monitored detection efficiency."""

        probabilities = self.routing_probabilities

        return sum(
            probabilities[name] * detector.efficiency
            for name, detector in self.detectors.items()
        )


@dataclasses.dataclass
class Arm:
    optical_transmission: float
    coupling_efficiency: float
    analyser_transmission: float
    bb84_stage: BB84Stage

    @property
    def collection_efficiency(self) -> float:
        """Calculate the collection efficiency of the arm."""

        return (
            self.optical_transmission
            * self.coupling_efficiency
        )

    @property
    def pre_detector_efficiency(self) -> float:
        """Calculate the efficiency before photon detection."""

        return (
            self.collection_efficiency
            * self.analyser_transmission
        )

    @property
    def monitored_efficiency(self) -> float:
        """Calculate the nominal monitored efficiency."""

        return (
            self.pre_detector_efficiency
            * self.bb84_stage.monitored_efficiency
        )


@dataclasses.dataclass
class Source:
    """
    Parameters
    ----------
    pump_power : float
        mW
    """
    pump_power: float

    # TODO: calculate from the physical properties of the source.
    pair_brightness: float

    density_matrix: typing.Optional[np.ndarray] = None

    @property
    def pair_rate(self) -> float:
        """Calculate the pair-generation rate."""

        return self.pair_brightness * self.pump_power

    @property
    def state(self) -> np.ndarray:
        """Return the density matrix of the generated state."""

        if self.density_matrix is None:
            # Default to an ideal Phi+ Bell state.
            state = np.array(
                [1, 0, 0, 1],
                dtype=complex,
            ) / math.sqrt(2)

            return np.outer(state, state.conj())

        density_matrix = np.asarray(
            self.density_matrix,
            dtype=complex,
        )

        if density_matrix.shape != (4, 4):
            raise ValueError(
                'The density matrix must have shape (4, 4).'
            )

        if not np.all(np.isfinite(density_matrix)):
            raise ValueError(
                'The density matrix contains non-finite values.'
            )

        if not np.allclose(
            density_matrix,
            density_matrix.conj().T,
        ):
            raise ValueError(
                'The density matrix must be Hermitian.'
            )

        if not np.isclose(
            np.trace(density_matrix),
            1.0,
        ):
            raise ValueError(
                'The density matrix must have unit trace.'
            )

        if np.min(np.linalg.eigvalsh(density_matrix)) < -1e-10:
            raise ValueError(
                'The density matrix must be positive semidefinite.'
            )

        return density_matrix


@dataclasses.dataclass
class Timetagger:
    """
    Parameters
    ----------
    resolution : float
        s
    jitter : float
        s
    coincidence_window : float
        s
    duration : float
        s
    """
    resolution: float
    jitter: float
    coincidence_window: float
    duration: float
