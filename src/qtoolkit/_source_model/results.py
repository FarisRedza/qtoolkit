import dataclasses


@dataclasses.dataclass
class DetectorResult:
    routing_probability: float
    efficiency: float
    dead_time_efficiency: float
    effective_efficiency: float
    true_singles: float
    dark_counts: float
    measured_singles: float


@dataclasses.dataclass
class CoincidenceResult:
    joint_probability: float
    timing_imprecision: float
    window_efficiency: float
    true_coincidences: float
    accepted_coincidences: float
    accidental_coincidences: float
    measured_coincidences: float


@dataclasses.dataclass
class RatesResult:
    """
    Parameters
    ----------
    pair_rate : float
    estimated_pair_rate : float

    signal_detectors : dict[str, DetectorResult]
    idler_detectors : dict[str, DetectorResult]
    coincidences : dict[tuple[str, str], CoincidenceResult]

    signal_true_singles : float
    idler_true_singles : float

    signal_singles : float
    idler_singles : float

    true_coincidences : float
    accepted_coincidences : float
    accidental_coincidences : float
    measured_coincidences : float

    timing_imprecision : float
    window_efficiency : float

    signal_monitored_fraction : float
    idler_monitored_fraction : float
    joint_monitored_fraction : float

    signal_dead_time_efficiency : float
    idler_dead_time_efficiency : float

    heralding_signal : float
    heralding_idler : float
    heralding_symmetric : float

    measured_heralding_signal : float
    measured_heralding_idler : float
    measured_heralding_symmetric : float

    corrected_signal_singles : float
    corrected_idler_singles : float
    corrected_coincidences : float

    corrected_heralding_signal : float
    corrected_heralding_idler : float
    corrected_heralding_symmetric : float

    detected_brightness : float
    measured_brightness : float
    corrected_brightness : float

    car : float
        coincidence-to-accidentals ratio
    """
    pair_rate: float
    estimated_pair_rate: float

    signal_detectors: dict[str, DetectorResult]
    idler_detectors: dict[str, DetectorResult]
    coincidences: dict[tuple[str, str], CoincidenceResult]

    signal_true_singles: float
    idler_true_singles: float

    signal_singles: float
    idler_singles: float

    true_coincidences: float
    accepted_coincidences: float
    accidental_coincidences: float
    measured_coincidences: float

    timing_imprecision: float
    window_efficiency: float

    signal_monitored_fraction: float
    idler_monitored_fraction: float
    joint_monitored_fraction: float

    signal_dead_time_efficiency: float
    idler_dead_time_efficiency: float

    heralding_signal: float
    heralding_idler: float
    heralding_symmetric: float

    measured_heralding_signal: float
    measured_heralding_idler: float
    measured_heralding_symmetric: float

    corrected_signal_singles: float
    corrected_idler_singles: float
    corrected_coincidences: float

    corrected_heralding_signal: float
    corrected_heralding_idler: float
    corrected_heralding_symmetric: float

    detected_brightness: float
    measured_brightness: float
    corrected_brightness: float

    car: float
