"""Scan a multi-channel 5%-MgO:PPLN crystal for 520-nm type-0 SPDC.

Run: python ppln_520nm_channel_scan.py
Requires: qtoolkit, numpy, scipy, matplotlib.

The grating periods are specified at qtoolkit's 19 C reference temperature.
The model uses principal extraordinary refractive indices (no angle fit).
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from qtoolkit.spdc import (
    MgOLithiumNiobate, RefractiveIndexAxis, conjugate_wavelength,
    find_poling_period, wavevector_mismatch,
)

# --------------------------- Editable settings ---------------------------
PUMP_NM = 520.0
SHORT_RANGE_NM = (770.0, 790.0)
TARGET_SHORT_NM = 785.0
TEMPERATURE_RANGE_C = (20.0, 180.0)  # Exploratory, NOT an oven safety limit
CURRENT_TEMPERATURE_C = 84.0
POLING_PERIODS_UM = (6.85, 7.15, 7.45, 7.75, 8.05, 8.35, 8.65)
CRYSTAL_LENGTH_MM = 20.0
WAVELENGTH_SAMPLES = 501
TEMPERATURE_SAMPLES = 321
OUTPUT_DIR = Path(__file__).parent.resolve()
# ------------------------------------------------------------------------

MATERIAL = MgOLithiumNiobate()
AXIS = RefractiveIndexAxis.EXTRAORDINARY
PUMP_M = PUMP_NM * 1e-9
LENGTH_M = CRYSTAL_LENGTH_MM * 1e-3


def mismatch(short_nm: float | np.ndarray, temp_c: float, period_um: float):
    """Return Δk (rad/m), with the other photon set by energy conservation."""
    short_m = np.asarray(short_nm) * 1e-9
    telecom_m = conjugate_wavelength(PUMP_M, short_m)
    return wavevector_mismatch(
        pump_wavelength=PUMP_M,
        signal_wavelength=telecom_m,
        idler_wavelength=short_m,
        temperature=float(temp_c),
        poling_period=period_um * 1e-6,
        material=MATERIAL,
        pump_axis=AXIS,
        signal_axis=AXIS,
        idler_axis=AXIS,
    )


def find_roots_at_temperature(temp_c: float, period_um: float, grid_nm: np.ndarray):
    """Find all bracketed Δk=0 roots across the requested wavelength interval."""
    values = np.asarray(mismatch(grid_nm, temp_c, period_um))
    roots = []
    for i in range(len(grid_nm) - 1):
        a, b = float(grid_nm[i]), float(grid_nm[i + 1])
        fa, fb = float(values[i]), float(values[i + 1])
        if fa == 0:
            roots.append(a)
        elif fa * fb < 0:
            roots.append(float(brentq(
                lambda nm: float(mismatch(nm, temp_c, period_um)), a, b,
                xtol=1e-11,
            )))
    if values[-1] == 0:
        roots.append(float(grid_nm[-1]))
    return sorted(set(round(r, 9) for r in roots))


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    wavelength_nm = np.linspace(*SHORT_RANGE_NM, WAVELENGTH_SAMPLES)
    temperatures_c = np.linspace(*TEMPERATURE_RANGE_C, TEMPERATURE_SAMPLES)
    all_roots = []
    summaries = []
    maps = {}

    print(f'Pump: {PUMP_NM:g} nm; short photon: {SHORT_RANGE_NM[0]:g}–'
          f'{SHORT_RANGE_NM[1]:g} nm; temperature: '
          f'{TEMPERATURE_RANGE_C[0]:g}–{TEMPERATURE_RANGE_C[1]:g} °C')
    print(f'Telecom at {TARGET_SHORT_NM:g} nm: '
          f'{conjugate_wavelength(PUMP_M, TARGET_SHORT_NM * 1e-9) * 1e9:.3f} nm')
    print('\nRequired poling periods for the target wavelength:')
    for t in (CURRENT_TEMPERATURE_C, 100.0, 140.0, 180.0):
        required = find_poling_period(
            pump_wavelength=PUMP_M,
            signal_wavelength=conjugate_wavelength(PUMP_M, TARGET_SHORT_NM * 1e-9),
            idler_wavelength=TARGET_SHORT_NM * 1e-9,
            temperature=t,
            material=MATERIAL,
            pump_axis=AXIS,
            signal_axis=AXIS,
            idler_axis=AXIS,
        )
        print(f'  {t:6.1f} °C: {required * 1e6:.5f} µm')

    for period in POLING_PERIODS_UM:
        dk_grid = np.array([mismatch(wavelength_nm, t, period)
                            for t in temperatures_c], dtype=float)
        # Longitudinal phase-matching intensity relative to perfect matching.
        efficiency = np.sinc(dk_grid * LENGTH_M / (2 * np.pi)) ** 2
        maps[period] = efficiency
        roots_for_channel = []
        for t in temperatures_c:
            for short in find_roots_at_temperature(float(t), period, wavelength_nm):
                row = {
                    'period_um': period,
                    'temperature_C': float(t),
                    'short_nm': short,
                    'telecom_nm': float(conjugate_wavelength(PUMP_M, short * 1e-9) * 1e9),
                }
                all_roots.append(row)
                roots_for_channel.append(row)
        # Best exact phase-matched configuration: favor short photon near 785 nm,
        # then temperature near 84 C (lexicographic ranking).
        best = min(roots_for_channel,
                   key=lambda r: (abs(r['short_nm'] - TARGET_SHORT_NM),
                                  abs(r['temperature_C'] - CURRENT_TEMPERATURE_C))) \
            if roots_for_channel else None
        current_dk = np.asarray(mismatch(wavelength_nm, CURRENT_TEMPERATURE_C, period))
        current_eff = np.sinc(current_dk * LENGTH_M / (2 * np.pi)) ** 2
        current_idx = int(np.argmax(current_eff))
        summaries.append({
            'period_um': period,
            'exact_roots_found': len(roots_for_channel),
            'best_root_temperature_C': best['temperature_C'] if best else '',
            'best_root_short_nm': best['short_nm'] if best else '',
            'best_root_telecom_nm': best['telecom_nm'] if best else '',
            'max_relative_efficiency_at_84C': float(current_eff[current_idx]),
            'best_short_nm_at_84C': float(wavelength_nm[current_idx]),
        })
        if best:
            print(f'Channel {period:.2f} µm: exact root near '
                  f'{best["short_nm"]:.3f} / {best["telecom_nm"]:.3f} nm '
                  f'at {best["temperature_C"]:.2f} °C '
                  f'({len(roots_for_channel)} sampled roots)')
        else:
            print(f'Channel {period:.2f} µm: no exact roots in scanned range')
        print(f'    At 84 °C, max sinc² = {current_eff[current_idx]:.4g} '
              f'at {wavelength_nm[current_idx]:.3f} nm')

    def save_csv(name, rows, fields):
        with (OUTPUT_DIR / name).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    save_csv('phase_matched_solutions.csv', all_roots,
             ['period_um', 'temperature_C', 'short_nm', 'telecom_nm'])
    save_csv('channel_summary.csv', summaries, list(summaries[0]))

    # 7-panel map: each channel has its own sinc² efficiency scale (0..1).
    fig, axes = plt.subplots(len(POLING_PERIODS_UM), 1, figsize=(10, 17),
                             sharex=True, sharey=True, constrained_layout=True)
    for ax, period in zip(axes, POLING_PERIODS_UM):
        mesh = ax.pcolormesh(wavelength_nm, temperatures_c, maps[period],
                             shading='auto', vmin=0, vmax=1, cmap='viridis')
        selected = [r for r in all_roots if r['period_um'] == period]
        if selected:
            ax.plot([r['short_nm'] for r in selected],
                    [r['temperature_C'] for r in selected],
                    '.', color='white', markersize=2, label='Δk = 0')
        ax.axhline(CURRENT_TEMPERATURE_C, color='tomato', linestyle='--',
                   linewidth=1, label='Current 84 °C')
        ax.axvline(TARGET_SHORT_NM, color='white', linestyle=':', linewidth=1)
        ax.set_ylabel(f'{period:.2f} µm\nTemp (°C)')
    axes[-1].set_xlabel('Short-wavelength photon (nm)')
    fig.colorbar(mesh, ax=axes, label='Relative sinc² phase-matching intensity',
                 shrink=0.6)
    fig.suptitle(f'{PUMP_NM:g} nm pump, type-0 MgO:PPLN, L={CRYSTAL_LENGTH_MM:g} mm')
    fig.savefig(OUTPUT_DIR / 'phase_matching_maps.png', dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for period in POLING_PERIODS_UM:
        curve = np.asarray(mismatch(wavelength_nm, CURRENT_TEMPERATURE_C, period))
        ax.plot(wavelength_nm, np.sinc(curve * LENGTH_M / (2 * np.pi)) ** 2,
                label=f'{period:.2f} µm')
    ax.set(xlabel='Short-wavelength photon (nm)',
           ylabel='Relative sinc² phase-matching intensity',
           title=f'Comparison of channels at {CURRENT_TEMPERATURE_C:g} °C')
    ax.axvline(TARGET_SHORT_NM, linestyle=':', color='black', linewidth=1)
    ax.legend(title='Poling period', ncol=2)
    fig.savefig(OUTPUT_DIR / 'channels_at_84C.png', dpi=180)
    plt.close(fig)

    print(f'\nSaved CSV tables and plots to {OUTPUT_DIR.resolve()}')
    print('NOTE: sinc² is a phase-matching factor, not absolute pair brightness.')
    print('NOTE: roots are searched on a finite grid; narrow branches may be missed.')


if __name__ == '__main__':
    main()