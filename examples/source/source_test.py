import pathlib

from qtoolkit._source_model import (
    config,
    printing,
    source,
)

DIR = pathlib.Path(__file__).parent.resolve()


if __name__ == '__main__':
    src, sig_arm, idl_arm, tt = config.load_config(
        path=DIR.joinpath(
            'configs',
            'default.yaml',
        )
    )

    res = source.calculate_rates(
        source=src,
        signal=sig_arm,
        idler=idl_arm,
        timetagger=tt,
    )
    printing.print_rates_result(
        source=src,
        signal=sig_arm,
        idler=idl_arm,
        timetagger=tt,
        results=res,
    )