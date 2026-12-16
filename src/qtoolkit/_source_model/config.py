from pathlib import Path

import yaml

from .components import (
    Arm,
    Detector,
    BB84Stage,
    Timetagger,
    Source,
)


def load_arm(config: dict) -> Arm:
    arm_config = dict(config)
    stage_config = dict(arm_config.pop('bb84_stage'))

    for name in ('tt', 'tr', 'rt', 'rr'):
        key = f'detector_{name}'
        detector = stage_config.get(key)
        if detector is not None:
            stage_config[key] = Detector(**detector)

    return Arm(
        **arm_config,
        bb84_stage=BB84Stage(**stage_config),
    )


def load_config(path: Path) -> tuple[Source, Arm, Arm, Timetagger]:
    with path.open(encoding='utf-8') as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError('Configuration must be a mapping.')

    expected = {'source', 'signal', 'idler', 'timetagger'}
    if config.keys() != expected:
        raise ValueError(f'Expected configuration sections: {sorted(expected)}')

    return (
        Source(**config['source']),
        load_arm(config['signal']),
        load_arm(config['idler']),
        Timetagger(**config['timetagger']),
    )
