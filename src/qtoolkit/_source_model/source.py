import math

import numpy as np

from qtoolkit.qkd import cw

from .components import (
    Arm,
    Timetagger,
    Source,
)
from .results import (
    DetectorResult,
    CoincidenceResult,
    RatesResult,

)


def safe_divide(
        numerator: float,
        denominator: float,
) -> float:
    """Divide two quantities, returning NaN if undefined."""

    if denominator == 0:
        return float('nan')

    return numerator / denominator


def measurement_probability(
        density_matrix: np.ndarray,
        operator: np.ndarray,
) -> float:
    """Calculate a measurement probability using the Born rule."""

    probability = float(
        np.trace(density_matrix @ operator).real
    )

    # Remove small floating-point errors.
    return float(np.clip(probability, 0.0, 1.0))


def calculate_probabilities(
        source: Source,
        signal: Arm,
        idler: Arm,
) -> tuple[
    dict[str, float],
    dict[str, float],
    dict[tuple[str, str], float],
]:
    """Calculate marginal and joint measurement probabilities."""

    density_matrix = source.state

    identity = np.eye(2, dtype=complex)

    operators_s = signal.bb84_stage.measurement_operators
    operators_i = idler.bb84_stage.measurement_operators

    probabilities_s = {
        name: measurement_probability(
            density_matrix,
            np.kron(operator, identity),
        )
        for name, operator in operators_s.items()
    }

    probabilities_i = {
        name: measurement_probability(
            density_matrix,
            np.kron(identity, operator),
        )
        for name, operator in operators_i.items()
    }

    joint_probabilities = {
        (name_s, name_i): measurement_probability(
            density_matrix,
            np.kron(operator_s, operator_i),
        )
        for name_s, operator_s in operators_s.items()
        for name_i, operator_i in operators_i.items()
    }

    return (
        probabilities_s,
        probabilities_i,
        joint_probabilities,
    )


def calculate_detector_rates(
        source: Source,
        arm: Arm,
        probabilities: dict[str, float],
) -> dict[str, DetectorResult]:
    """Calculate the singles rates of individual detectors."""

    results = {}

    for name, detector in arm.bb84_stage.detectors.items():
        routing_probability = probabilities[name]

        efficiency = (
            arm.pre_detector_efficiency
            * routing_probability
            * detector.efficiency
        )

        dead_time_efficiency = (
            cw.detector_dead_time_efficiency(
                brightness=source.pair_rate,
                efficiency=efficiency,
                dead_time=detector.dead_time,
                number_of_detectors=1,
            )
        )

        effective_efficiency = (
            efficiency * dead_time_efficiency
        )

        true_singles = cw.true_singles_rate(
            brightness=source.pair_rate,
            efficiency=effective_efficiency,
        )

        measured_singles = cw.measured_singles_rate(
            true_singles_rate=true_singles,
            dark_count_rate=detector.dark_count_rate,
        )

        results[name] = DetectorResult(
            routing_probability=routing_probability,
            efficiency=efficiency,
            dead_time_efficiency=dead_time_efficiency,
            effective_efficiency=effective_efficiency,
            true_singles=true_singles,
            dark_counts=detector.dark_count_rate,
            measured_singles=measured_singles,
        )

    return results


def calculate_coincidence_rates(
        source: Source,
        signal: Arm,
        idler: Arm,
        timetagger: Timetagger,
        signal_results: dict[str, DetectorResult],
        idler_results: dict[str, DetectorResult],
        joint_probabilities: dict[tuple[str, str], float],
) -> dict[tuple[str, str], CoincidenceResult]:
    """Calculate coincidence rates for every detector pair."""

    results = {}

    for name_s, result_s in signal_results.items():
        detector_s = signal.bb84_stage.detectors[name_s]

        for name_i, result_i in idler_results.items():
            detector_i = idler.bb84_stage.detectors[name_i]

            joint_probability = joint_probabilities[
                name_s, name_i
            ]

            # The marginal routing probabilities must not be
            # included here, since they are already represented
            # by the joint measurement probability.
            efficiency_s = (
                signal.pre_detector_efficiency
                * detector_s.efficiency
                * result_s.dead_time_efficiency
            )

            efficiency_i = (
                idler.pre_detector_efficiency
                * detector_i.efficiency
                * result_i.dead_time_efficiency
            )

            true_coincidences = cw.true_coincidence_rate(
                brightness=(
                    source.pair_rate * joint_probability
                ),
                efficiency_a=efficiency_s,
                efficiency_b=efficiency_i,
            )

            timing_imprecision = math.sqrt(
                detector_s.jitter**2
                + detector_i.jitter**2
                + timetagger.jitter**2
            )

            if timing_imprecision == 0:
                window_efficiency = 1.0
            else:
                window_efficiency = (
                    cw.coincidence_window_efficiency(
                        coincidence_window=(
                            timetagger.coincidence_window
                        ),
                        timing_imprecision=timing_imprecision,
                    )
                )

            accepted_coincidences = (
                true_coincidences * window_efficiency
            )

            accidental_coincidences = (
                cw.accidental_coincidence_rate_approx(
                    measured_singles_a=(
                        result_s.measured_singles
                    ),
                    measured_singles_b=(
                        result_i.measured_singles
                    ),
                    coincidence_window=(
                        timetagger.coincidence_window
                    ),
                )
            )

            measured_coincidences = (
                cw.measured_coincidence_rate(
                    coincidence_window_efficiency=(
                        window_efficiency
                    ),
                    true_coincidence_rate=true_coincidences,
                    accidental_coincidence_rate=(
                        accidental_coincidences
                    ),
                )
            )

            results[name_s, name_i] = CoincidenceResult(
                joint_probability=joint_probability,
                timing_imprecision=timing_imprecision,
                window_efficiency=window_efficiency,
                true_coincidences=true_coincidences,
                accepted_coincidences=accepted_coincidences,
                accidental_coincidences=accidental_coincidences,
                measured_coincidences=measured_coincidences,
            )

    return results


def calculate_heralding(
        coincidences: float,
        singles_s: float,
        singles_i: float,
) -> tuple[float, float, float]:
    """Calculate directional and symmetric heralding efficiencies."""

    heralding_s = (
        cw.heralding_efficiency(
            coincidence_rate=coincidences,
            singles_rate=singles_i,
        )
        if singles_i > 0
        else float('nan')
    )

    heralding_i = (
        cw.heralding_efficiency(
            coincidence_rate=coincidences,
            singles_rate=singles_s,
        )
        if singles_s > 0
        else float('nan')
    )

    heralding_symmetric = cw.total_heralding_efficiency(
        heralding_efficiency_a=heralding_s,
        heralding_efficiency_b=heralding_i,
    )

    return heralding_s, heralding_i, heralding_symmetric


def calculate_dead_time_efficiency(
        results: dict[str, DetectorResult],
) -> float:
    """Calculate the aggregate dead-time efficiency of an arm."""

    efficiency = sum(
        result.efficiency
        for result in results.values()
    )

    effective_efficiency = sum(
        result.effective_efficiency
        for result in results.values()
    )

    return safe_divide(
        effective_efficiency,
        efficiency,
    )


def calculate_rates(
        source: Source,
        signal: Arm,
        idler: Arm,
        timetagger: Timetagger,
) -> RatesResult:
    """Calculate the expected performance of the photon source."""

    if source.pump_power <= 0:
        raise ValueError('Pump power must be positive.')

    if source.pair_brightness < 0:
        raise ValueError('Pair brightness cannot be negative.')

    if timetagger.coincidence_window <= 0:
        raise ValueError('Coincidence window must be positive.')

    if timetagger.duration <= 0:
        raise ValueError('Duration must be positive.')

    if not signal.bb84_stage.detectors:
        raise ValueError('No signal detectors configured.')

    if not idler.bb84_stage.detectors:
        raise ValueError('No idler detectors configured.')

    pair_rate = source.pair_rate

    # Calculate polarisation-dependent measurement probabilities.

    (
        probabilities_s,
        probabilities_i,
        joint_probabilities,
    ) = calculate_probabilities(
        source=source,
        signal=signal,
        idler=idler,
    )

    # Calculate individual detector rates.

    signal_results = calculate_detector_rates(
        source=source,
        arm=signal,
        probabilities=probabilities_s,
    )

    idler_results = calculate_detector_rates(
        source=source,
        arm=idler,
        probabilities=probabilities_i,
    )

    # Calculate individual detector-pair coincidence rates.

    coincidence_results = calculate_coincidence_rates(
        source=source,
        signal=signal,
        idler=idler,
        timetagger=timetagger,
        signal_results=signal_results,
        idler_results=idler_results,
        joint_probabilities=joint_probabilities,
    )

    # Aggregate singles rates.

    singles_s = sum(
        result.true_singles
        for result in signal_results.values()
    )

    singles_i = sum(
        result.true_singles
        for result in idler_results.values()
    )

    measured_singles_s = sum(
        result.measured_singles
        for result in signal_results.values()
    )

    measured_singles_i = sum(
        result.measured_singles
        for result in idler_results.values()
    )

    # Aggregate coincidence rates.

    true_coincidences = sum(
        result.true_coincidences
        for result in coincidence_results.values()
    )

    accepted_coincidences = sum(
        result.accepted_coincidences
        for result in coincidence_results.values()
    )

    accidental_coincidences = sum(
        result.accidental_coincidences
        for result in coincidence_results.values()
    )

    measured_coincidences = sum(
        result.measured_coincidences
        for result in coincidence_results.values()
    )

    # Aggregate timing performance.
    #
    # The timing imprecision is a coincidence-weighted RMS
    # summary, assuming all coincidence peaks are centred.

    timing_imprecision = math.sqrt(
        safe_divide(
            sum(
                result.timing_imprecision**2
                * result.true_coincidences
                for result in coincidence_results.values()
            ),
            true_coincidences,
        )
    )

    window_efficiency = safe_divide(
        accepted_coincidences,
        true_coincidences,
    )

    # Aggregate detector dead-time efficiencies.

    dead_time_s = calculate_dead_time_efficiency(
        signal_results,
    )

    dead_time_i = calculate_dead_time_efficiency(
        idler_results,
    )

    # Noise-subtracted heralding efficiencies.

    (
        heralding_s,
        heralding_i,
        heralding_symmetric,
    ) = calculate_heralding(
        coincidences=accepted_coincidences,
        singles_s=singles_s,
        singles_i=singles_i,
    )

    # Measured heralding efficiencies, including noise.

    (
        measured_heralding_s,
        measured_heralding_i,
        measured_heralding_symmetric,
    ) = calculate_heralding(
        coincidences=measured_coincidences,
        singles_s=measured_singles_s,
        singles_i=measured_singles_i,
    )

    # Calculate the actual monitored fractions for this state.

    monitored_fraction_s = sum(
        result.routing_probability
        for result in signal_results.values()
    )

    monitored_fraction_i = sum(
        result.routing_probability
        for result in idler_results.values()
    )

    joint_monitored_fraction = sum(
        result.joint_probability
        for result in coincidence_results.values()
    )

    # Correction for unmonitored optical outputs.
    #
    # These corrections assume that the monitored outputs
    # are representative of the unmonitored outputs in terms
    # of optical transmission and detector performance.

    corrected_singles_s = safe_divide(
        singles_s,
        monitored_fraction_s,
    )

    corrected_singles_i = safe_divide(
        singles_i,
        monitored_fraction_i,
    )

    corrected_coincidences = safe_divide(
        accepted_coincidences,
        joint_monitored_fraction,
    )

    (
        corrected_heralding_s,
        corrected_heralding_i,
        corrected_heralding_symmetric,
    ) = calculate_heralding(
        coincidences=corrected_coincidences,
        singles_s=corrected_singles_s,
        singles_i=corrected_singles_i,
    )

    # Estimate the effective pair-generation rate.
    #
    # Use monitoring-corrected rates before timing-window
    # rejection. This remains an independent-loss estimate.

    corrected_true_coincidences = safe_divide(
        true_coincidences,
        joint_monitored_fraction,
    )

    if corrected_true_coincidences > 0:
        estimated_pair_rate = cw.brightness(
            true_singles_rate_a=corrected_singles_s,
            true_singles_rate_b=corrected_singles_i,
            true_coincidence_rate=corrected_true_coincidences,
        )
    else:
        estimated_pair_rate = float('nan')

    detected_brightness = (
        accepted_coincidences / source.pump_power
    )

    measured_brightness = (
        measured_coincidences / source.pump_power
    )

    corrected_brightness = (
        corrected_coincidences / source.pump_power
    )

    if accidental_coincidences > 0:
        car = (
            accepted_coincidences / accidental_coincidences
        )
    elif accepted_coincidences > 0:
        car = float('inf')
    else:
        car = float('nan')

    return RatesResult(
        pair_rate=pair_rate,
        estimated_pair_rate=estimated_pair_rate,

        signal_detectors=signal_results,
        idler_detectors=idler_results,
        coincidences=coincidence_results,

        signal_true_singles=singles_s,
        idler_true_singles=singles_i,

        signal_singles=measured_singles_s,
        idler_singles=measured_singles_i,

        true_coincidences=true_coincidences,
        accepted_coincidences=accepted_coincidences,
        accidental_coincidences=accidental_coincidences,
        measured_coincidences=measured_coincidences,

        timing_imprecision=timing_imprecision,
        window_efficiency=window_efficiency,

        signal_monitored_fraction=monitored_fraction_s,
        idler_monitored_fraction=monitored_fraction_i,
        joint_monitored_fraction=joint_monitored_fraction,

        signal_dead_time_efficiency=dead_time_s,
        idler_dead_time_efficiency=dead_time_i,

        heralding_signal=heralding_s,
        heralding_idler=heralding_i,
        heralding_symmetric=heralding_symmetric,

        measured_heralding_signal=measured_heralding_s,
        measured_heralding_idler=measured_heralding_i,
        measured_heralding_symmetric=(
            measured_heralding_symmetric
        ),

        corrected_signal_singles=corrected_singles_s,
        corrected_idler_singles=corrected_singles_i,
        corrected_coincidences=corrected_coincidences,

        corrected_heralding_signal=corrected_heralding_s,
        corrected_heralding_idler=corrected_heralding_i,
        corrected_heralding_symmetric=(
            corrected_heralding_symmetric
        ),

        detected_brightness=detected_brightness,
        measured_brightness=measured_brightness,
        corrected_brightness=corrected_brightness,

        car=car,
    )
