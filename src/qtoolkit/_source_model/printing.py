from .results import (
    DetectorResult,
    CoincidenceResult,
    RatesResult,
)
from .components import (
    Source,
    Arm,
    Timetagger,
)


def print_detector_results(
        results: dict[str, DetectorResult],
        duration: float,
) -> None:
    """Print the predicted performance of individual detectors."""

    print(
        f'{"Detector":<10} '
        f'{"Routing":>10} '
        f'{"Efficiency":>12} '
        f'{"Dead time":>12} '
        f'{"Rate (cps)":>15} '
        f'{"Counts":>15}'
    )

    for name, result in results.items():
        print(
            f'{name.upper():<10} '
            f'{result.routing_probability:>9.2%} '
            f'{result.efficiency:>11.2%} '
            f'{result.dead_time_efficiency:>11.2%} '
            f'{result.measured_singles:>15,.1f} '
            f'{result.measured_singles * duration:>15,.0f}'
        )


def print_coincidence_results(
        results: dict[tuple[str, str], CoincidenceResult],
        duration: float,
) -> None:
    """Print the predicted performance of individual detector pairs."""

    print(
        f'{"Pair":<10} '
        f'{"Probability":>12} '
        f'{"Jitter (ps)":>12} '
        f'{"True (cps)":>13} '
        f'{"Acc. (cps)":>12} '
        f'{"Rate (cps)":>13} '
        f'{"Counts":>13}'
    )

    for (name_s, name_i), result in results.items():
        name = f'{name_s.upper()}-{name_i.upper()}'

        print(
            f'{name:<10} '
            f'{result.joint_probability:>11.2%} '
            f'{result.timing_imprecision * 1e12:>12.1f} '
            f'{result.true_coincidences:>13,.1f} '
            f'{result.accidental_coincidences:>12,.1f} '
            f'{result.measured_coincidences:>13,.1f} '
            f'{result.measured_coincidences * duration:>13,.0f}'
        )


def print_rates_result(
        source: Source,
        signal: Arm,
        idler: Arm,
        timetagger: Timetagger,
        results: RatesResult,
) -> None:
    """Print a summary of the predicted source performance."""

    print('\n=== SOURCE PARAMETERS ===')
    print(f'Pump power:       {source.pump_power:.3f} mW')
    print(f'Pair brightness:  {source.pair_brightness:,.0f} pairs/s/mW')
    print(f'Pair rate:        {source.pair_rate:,.0f} pairs/s')

    print('\n=== ARM EFFICIENCIES ===')
    print(f'{"Parameter":<30} {"Signal":>12} {"Idler":>12}')

    parameters = {
        'Optical transmission': (
            signal.optical_transmission,
            idler.optical_transmission,
        ),
        'Fibre coupling': (
            signal.coupling_efficiency,
            idler.coupling_efficiency,
        ),
        'Collection efficiency': (
            signal.collection_efficiency,
            idler.collection_efficiency,
        ),
        'Analyser transmission': (
            signal.analyser_transmission,
            idler.analyser_transmission,
        ),
        'Pre-detector efficiency': (
            signal.pre_detector_efficiency,
            idler.pre_detector_efficiency,
        ),
        'Monitored fraction': (
            results.signal_monitored_fraction,
            results.idler_monitored_fraction,
        ),
        'Dead-time efficiency': (
            results.signal_dead_time_efficiency,
            results.idler_dead_time_efficiency,
        ),
        'Monitored efficiency': (
            sum(
                result.efficiency
                for result in results.signal_detectors.values()
            ),
            sum(
                result.efficiency
                for result in results.idler_detectors.values()
            ),
        ),
        'Effective efficiency': (
            sum(
                result.effective_efficiency
                for result in results.signal_detectors.values()
            ),
            sum(
                result.effective_efficiency
                for result in results.idler_detectors.values()
            ),
        ),
    }

    for name, (value_s, value_i) in parameters.items():
        print(f'{name:<30} {value_s:>11.2%} {value_i:>11.2%}')

    print('\n=== MEASUREMENT PARAMETERS ===')

    print(
        f'Timetagger resolution: '
        f'{timetagger.resolution * 1e12:.1f} ps'
    )

    print(
        f'Timetagger jitter:     '
        f'{timetagger.jitter * 1e12:.1f} ps'
    )

    print(
        f'Coincidence window:    '
        f'{timetagger.coincidence_window * 1e9:.3f} ns'
    )

    print(
        f'Timing imprecision:    '
        f'{results.timing_imprecision * 1e12:.1f} ps'
    )

    print(
        f'Window efficiency:     '
        f'{results.window_efficiency:.2%}'
    )

    print(
        f'Joint monitored fraction: '
        f'{results.joint_monitored_fraction:.2%}'
    )

    print(f'Duration:              {timetagger.duration:.1f} s')

    print('\n=== SIGNAL DETECTORS ===')

    print_detector_results(
        results.signal_detectors,
        timetagger.duration,
    )

    print('\n=== IDLER DETECTORS ===')

    print_detector_results(
        results.idler_detectors,
        timetagger.duration,
    )

    print('\n=== DETECTOR-PAIR COINCIDENCES ===')

    print_coincidence_results(
        results.coincidences,
        timetagger.duration,
    )

    print('\n=== PREDICTED COUNTS ===')
    print(f'{"Parameter":<30} {"Rate (cps)":>15} {"Counts":>15}')

    rates = {
        'Signal true singles': results.signal_true_singles,
        'Idler true singles': results.idler_true_singles,
        'Signal measured singles': results.signal_singles,
        'Idler measured singles': results.idler_singles,
        'True coincidences': results.true_coincidences,
        'Accepted coincidences': results.accepted_coincidences,
        'Accidental coincidences': results.accidental_coincidences,
        'Measured coincidences': results.measured_coincidences,
        'Corrected signal singles': results.corrected_signal_singles,
        'Corrected idler singles': results.corrected_idler_singles,
        'Corrected coincidences': results.corrected_coincidences,
    }

    for name, rate in rates.items():
        counts = rate * timetagger.duration
        print(f'{name:<30} {rate:>15,.1f} {counts:>15,.0f}')

    print('\n=== SOURCE PERFORMANCE ===')

    print(
        f'{"Parameter":<30} '
        f'{"Measured":>15} '
        f'{"Net":>15} '
        f'{"Corrected net":>15}'
    )

    for name, key in (
        ('Signal heralding', 'heralding_signal'),
        ('Idler heralding', 'heralding_idler'),
        ('Symmetric heralding', 'heralding_symmetric'),
    ):
        print(
            f'{name:<30} '
            f'{getattr(results, f"measured_{key}"):>14.2%} '
            f'{getattr(results, key):>14.2%} '
            f'{getattr(results, f"corrected_{key}"):>14.2%}'
        )

    print(
        f'{"Brightness (kHz/mW)":<30} '
        f'{results.measured_brightness / 1e3:>15.3f} '
        f'{results.detected_brightness / 1e3:>15.3f} '
        f'{results.corrected_brightness / 1e3:>15.3f}'
    )

    print(f'\nCAR: {results.car:.2f}')

    print(
        f'Estimated pair rate: '
        f'{results.estimated_pair_rate:,.0f} pairs/s'
    )

    print(
        f'Estimated pair brightness: '
        f'{results.estimated_pair_rate / source.pump_power:,.0f} '
        f'pairs/s/mW'
    )