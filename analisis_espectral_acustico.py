"""
================================================================================
  ANÁLISIS ESPECTRAL DE SEÑAL ACÚSTICA SINTÉTICA
  Ponderación A · Bandas de Tercio de Octava · Espectrograma · Detección de
  Eventos Impulsivos

  ⚠️  AVISO: Proyecto de portafolio con señales 100% SINTÉTICAS (generadas
  matemáticamente). No guarda relación con proyectos reales, clientes,
  metodologías propietarias ni datos confidenciales de empleadores actuales
  o anteriores. Normativas citadas (IEC 61672, ISO 1996, ISO 266) son de
  conocimiento público y su aplicación es meramente ilustrativa.

  Autor  : Alberto Lopardo
  LinkedIn: linkedin.com/in/alberto-lopardo-acustica
  Ref.   : IEC 61672-1:2013 / ISO 266:1997 / ISO 1996-2:2017
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
from scipy import signal
from scipy.signal import butter, lfilter, sosfilt, butter as ssbutter
import librosa
import librosa.display
import warnings
warnings.filterwarnings('ignore')

# ── Paleta ────────────────────────────────────────────────────────────────────
C_NAVY   = '#1B3A5C'
C_BLUE   = '#2E7DBF'
C_CYAN   = '#5DB8E0'
C_GREEN  = '#2E8B57'
C_RED    = '#C0392B'
C_ORANGE = '#E07B39'
C_MID    = '#4A4A4A'
C_GRID   = '#DDE3EA'

plt.rcParams.update({
    'font.family':       'DejaVu Sans',
    'axes.spines.top':   False,
    'axes.spines.right': False,
    'axes.grid':         True,
    'grid.color':        C_GRID,
    'grid.linewidth':    0.55,
    'axes.labelcolor':   C_NAVY,
    'xtick.color':       C_MID,
    'ytick.color':       C_MID,
    'figure.facecolor':  'white',
})

NOTE_TEXT = ('⚠  Señales sintéticas generadas matemáticamente — '
             'no representan mediciones reales ni datos de ningún cliente o empleador.')

# ==============================================================================
# 1. PARÁMETROS DE SIMULACIÓN
# ==============================================================================
FS       = 44100          # Hz — estándar de audio profesional
DURACION = 10.0           # segundos
N        = int(FS * DURACION)
t        = np.linspace(0, DURACION, N, endpoint=False)

rng = np.random.default_rng(2024)

# ==============================================================================
# 2. GENERACIÓN DE SEÑAL SINTÉTICA COMPUESTA
# ==============================================================================
# Escenario: zona mixta residencial/industrial
#   - Componente 1: ruido de tráfico (banda 20 Hz – 2 kHz)
#   - Componente 2: tono fundamental de motor diésel (120 Hz) + armónicos
#   - Componente 3: evento impulsivo tipo claxon (~1 kHz, t = 5 s)

# ── C1: Ruido de tráfico (ruido blanco filtrado en banda de tráfico) ──────────
ruido_blanco    = rng.normal(0, 1, N)
sos_trafico     = butter(4, [20/(FS/2), 2000/(FS/2)], btype='band', output='sos')
ruido_trafico   = sosfilt(sos_trafico, ruido_blanco) * 0.30

# ── C2: Componente tonal — motor diésel 120 Hz + 2° y 3° armónico ────────────
senal_tonal = (0.40 * np.sin(2*np.pi * 120 * t) +
               0.20 * np.sin(2*np.pi * 240 * t) +
               0.10 * np.sin(2*np.pi * 360 * t))

# Modulación de amplitud lenta para simular aceleración/desaceleración
env_tonal  = 1.0 + 0.15 * np.sin(2*np.pi * 0.3 * t)
senal_tonal *= env_tonal

# ── C3: Evento impulsivo — claxon a t = 5 s, duración 100 ms, 1 kHz ─────────
impulso    = np.zeros(N)
idx_imp    = int(5.0 * FS)
len_imp    = int(0.10 * FS)
ventana    = np.hanning(len_imp)
impulso[idx_imp : idx_imp + len_imp] = ventana * 2.0
senal_impulso = impulso * np.sin(2*np.pi * 1000 * t)

# ── Señal compuesta + normalización ──────────────────────────────────────────
senal_raw = ruido_trafico + senal_tonal + senal_impulso
senal_raw = senal_raw / np.max(np.abs(senal_raw))

print(f"✅  Señal sintética generada — {N} muestras @ {FS} Hz — {DURACION} s")
print(f"    Componentes: ruido tráfico (20–2000 Hz) + tonal 120 Hz + impulso 1 kHz @ 5 s")

# ==============================================================================
# 3. FILTRO DE PONDERACIÓN A (IEC 61672-1:2013)
# ==============================================================================

def coef_ponderacion_a(fs):
    """
    Filtro de ponderación A conforme IEC 61672-1.
    Implementación mediante la transformada bilineal sobre la función de
    transferencia analítica normalizada.
    """
    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    w1 = 2*np.pi*f1;  w2 = 2*np.pi*f2
    w3 = 2*np.pi*f3;  w4 = 2*np.pi*f4

    # Numerador analógico (ganancia unitaria a 1 kHz: +2.0 dB corregido)
    K = (w4**2) * (10**(2.0/20))
    num = [K, 0, 0, 0, 0]
    den = np.polymul(
        np.polymul([1, 2*w1, w1**2], [1, 2*w4, w4**2]),
        np.polymul([1, w2],          [1, w3])
    )
    b, a = signal.bilinear(num, den, fs)
    return b, a

b_a, a_a = coef_ponderacion_a(FS)
senal_a   = lfilter(b_a, a_a, senal_raw)

# Respuesta en frecuencia del filtro
f_resp  = np.logspace(1, np.log10(FS/2), 800)
_, h_a  = signal.freqz(b_a, a_a, worN=f_resp, fs=FS)
h_a_db  = 20 * np.log10(np.abs(h_a) + 1e-12)

print(f"✅  Filtro de ponderación A aplicado (IEC 61672-1)")

# ==============================================================================
# 4. ANÁLISIS ESPECTRAL — FFT
# ==============================================================================
freqs    = np.fft.rfftfreq(N, 1/FS)
fft_raw  = np.abs(np.fft.rfft(senal_raw))  / N
fft_a    = np.abs(np.fft.rfft(senal_a))    / N
fft_raw_db = 20 * np.log10(fft_raw + 1e-12)
fft_a_db   = 20 * np.log10(fft_a   + 1e-12)

# ==============================================================================
# 5. BANDAS DE TERCIO DE OCTAVA (ISO 266)
# ==============================================================================
FC_TOB = np.array([31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000])

def niveles_tob(x, fs, fc_arr):
    """Nivel RMS en dB por banda de tercio de octava (orden 4 Butterworth)."""
    niveles = []
    for fc in fc_arr:
        f_lo = fc / 2**(1/6)
        f_hi = fc * 2**(1/6)
        f_lo = max(f_lo, 20)
        f_hi = min(f_hi, fs/2 * 0.99)
        sos  = butter(4, [f_lo/(fs/2), f_hi/(fs/2)], btype='band', output='sos')
        xf   = sosfilt(sos, x)
        rms  = np.sqrt(np.mean(xf**2))
        niveles.append(20 * np.log10(rms + 1e-12))
    return np.array(niveles)

tob_raw = niveles_tob(senal_raw, FS, FC_TOB)
tob_a   = niveles_tob(senal_a,   FS, FC_TOB)

print(f"✅  Bandas de tercio de octava calculadas (ISO 266)")

# ==============================================================================
# 6. ESPECTROGRAMA (STFT vía librosa)
# ==============================================================================
D     = librosa.stft(senal_raw, n_fft=2048, hop_length=512, window='hann')
S_db  = librosa.amplitude_to_db(np.abs(D), ref=np.max)

# ==============================================================================
# 7. FIGURA 1 — ANÁLISIS COMPLETO (6 paneles)
# ==============================================================================

fig = plt.figure(figsize=(16, 12))
gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

# ── Panel 1: Dominio temporal ─────────────────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(t, senal_raw, lw=0.4, color=C_BLUE, alpha=0.80)
# Resaltar evento impulsivo
ax1.axvspan(5.0, 5.12, color=C_ORANGE, alpha=0.30, label='Evento impulsivo')
ax1.set_xlim(0, DURACION)
ax1.set_xlabel('Tiempo (s)', fontsize=10, fontweight='bold')
ax1.set_ylabel('Amplitud (normalizada)', fontsize=10, fontweight='bold')
ax1.set_title('1 — Señal Acústica Compuesta (Dominio Temporal)', fontsize=10,
              fontweight='bold', color=C_NAVY)
ax1.legend(fontsize=9, framealpha=.9)
ax1.text(5.06, 0.88, 'Claxon\n~1 kHz', ha='center', fontsize=8,
         color=C_ORANGE, fontweight='bold')

# ── Panel 2: Espectrograma ────────────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
img = librosa.display.specshow(S_db, sr=FS, x_axis='time', y_axis='log',
                               ax=ax2, cmap='magma', hop_length=512)
cbar = fig.colorbar(img, ax=ax2, pad=0.02)
cbar.set_label('dB', fontsize=9, color=C_NAVY)
ax2.axvline(x=5.0,  color='white', lw=1.2, ls='--', alpha=.7)
ax2.axvline(x=5.12, color='white', lw=1.2, ls='--', alpha=.7)
ax2.set_xlabel('Tiempo (s)', fontsize=10, fontweight='bold')
ax2.set_ylabel('Frecuencia (Hz)', fontsize=10, fontweight='bold')
ax2.set_title('2 — Espectrograma STFT (Escala Log-Frecuencia)', fontsize=10,
              fontweight='bold', color=C_NAVY)

# ── Panel 3: FFT — sin ponderación vs ponderación A ──────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
ax3.semilogx(freqs[1:], fft_raw_db[1:], lw=1.0, color=C_BLUE,  alpha=.75,
             label='Sin ponderación (dB)')
ax3.semilogx(freqs[1:], fft_a_db[1:],   lw=1.5, color=C_RED,   alpha=.90,
             label='Ponderación A (dBA)')
# Anotar componentes tonales
for f, lbl in [(120, '120 Hz\n(diésel)'), (240, '240 Hz\n(2°arm.)'), (1000, '1 kHz\n(impulso)')]:
    idx = np.argmin(np.abs(freqs - f))
    ax3.annotate(lbl, xy=(f, fft_raw_db[idx]),
                 xytext=(f * 1.6, fft_raw_db[idx] + 8),
                 arrowprops=dict(arrowstyle='->', color=C_NAVY, lw=.9),
                 fontsize=7.5, color=C_NAVY)
ax3.set_xlim(20, 10000)
ax3.set_ylim(-85, 5)
ax3.set_xlabel('Frecuencia (Hz)', fontsize=10, fontweight='bold')
ax3.set_ylabel('Magnitud (dB)', fontsize=10, fontweight='bold')
ax3.set_title('3 — Espectro FFT: Sin ponderación vs. Ponderación A', fontsize=10,
              fontweight='bold', color=C_NAVY)
ax3.legend(fontsize=9, framealpha=.9)

# ── Panel 4: Bandas de tercio de octava ───────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
x4  = np.arange(len(FC_TOB))
w4  = 0.35
ax4.bar(x4 - w4/2, tob_raw, w4, color=C_BLUE, alpha=.85, label='Sin ponderación (dB)', zorder=3)
ax4.bar(x4 + w4/2, tob_a,   w4, color=C_RED,  alpha=.80, label='Ponderación A (dBA)',   zorder=3)
ax4.set_xticks(x4)
ax4.set_xticklabels([str(int(f)) for f in FC_TOB], fontsize=9)
ax4.set_xlabel('Frecuencia central de banda (Hz)', fontsize=10, fontweight='bold')
ax4.set_ylabel('Nivel (dB)', fontsize=10, fontweight='bold')
ax4.set_title('4 — Bandas de Tercio de Octava (ISO 266)', fontsize=10,
              fontweight='bold', color=C_NAVY)
ax4.legend(fontsize=9, framealpha=.9)

# ── Panel 5: Respuesta del filtro de ponderación A ────────────────────────────
ax5 = fig.add_subplot(gs[2, 0])
ax5.semilogx(f_resp, h_a_db, color=C_RED, lw=2.0, label='Ponderación A')
ax5.axhline(0,   color=C_GREEN, ls='--', lw=1.2, alpha=.8, label='0 dB @ 1 kHz')
ax5.axhline(-3,  color='gray',  ls=':',  lw=0.9, alpha=.7)
ax5.axhline(-10, color='gray',  ls=':',  lw=0.9, alpha=.7)
# Puntos de referencia normativos
refs = [(31.5, -39.4), (125, -16.1), (250, -8.6),
        (500, -3.2), (1000, 0.0), (2000, 1.2), (4000, 1.0), (8000, -1.1)]
ax5.scatter([r[0] for r in refs], [r[1] for r in refs],
            s=30, color=C_RED, zorder=5, label='Valores normativos (IEC 61672)')
ax5.set_xlim(10, FS//2)
ax5.set_ylim(-55, 8)
ax5.set_xlabel('Frecuencia (Hz)', fontsize=10, fontweight='bold')
ax5.set_ylabel('Ganancia (dB)', fontsize=10, fontweight='bold')
ax5.set_title('5 — Respuesta del Filtro de Ponderación A (IEC 61672-1)',
              fontsize=10, fontweight='bold', color=C_NAVY)
ax5.legend(fontsize=8.5, framealpha=.9)

# ── Panel 6: Zoom evento impulsivo + envolvente ───────────────────────────────
ax6 = fig.add_subplot(gs[2, 1])
i0, i1 = int(4.8*FS), int(5.4*FS)
t_zoom  = t[i0:i1]
s_zoom  = senal_raw[i0:i1]
# Envolvente analítica
envolvente = np.abs(signal.hilbert(s_zoom))
ax6.plot(t_zoom, s_zoom,     lw=0.6,  color=C_BLUE,   alpha=.75, label='Señal')
ax6.plot(t_zoom, envolvente, lw=1.8,  color=C_ORANGE,  alpha=.90, label='Envolvente (Hilbert)')
ax6.plot(t_zoom, -envolvente, lw=1.8, color=C_ORANGE,  alpha=.90)
ax6.axvspan(5.0, 5.10, color=C_ORANGE, alpha=.15)
ax6.axvline(5.0,  color=C_RED, lw=1.2, ls='--', alpha=.8)
ax6.axvline(5.10, color=C_RED, lw=1.2, ls='--', alpha=.8)
ax6.set_xlabel('Tiempo (s)', fontsize=10, fontweight='bold')
ax6.set_ylabel('Amplitud', fontsize=10, fontweight='bold')
ax6.set_title('6 — Zoom Evento Impulsivo + Envolvente Analítica (Hilbert)',
              fontsize=10, fontweight='bold', color=C_NAVY)
ax6.legend(fontsize=9, framealpha=.9)
ax6.set_xlim(4.8, 5.4)

fig.suptitle('Análisis Espectral de Señal Acústica Sintética — Escenario Urbano\n'
             'Ponderación A · Tercio de Octava · Espectrograma · IEC 61672 / ISO 266',
             fontsize=13, fontweight='bold', color=C_NAVY, y=1.01)
fig.text(0.01, -0.01, NOTE_TEXT, fontsize=7.5, color='gray', style='italic')

plt.savefig('/home/claude/analisis_espectral_fig1.png', dpi=160, bbox_inches='tight')
plt.close()
print("Fig 1 — Análisis completo 6 paneles: OK")

# ==============================================================================
# 8. FIGURA 2 — COMPARATIVA SPECTRAL DETALLADA (publicación independiente)
# ==============================================================================

fig2, axes = plt.subplots(1, 2, figsize=(14, 5.5))

# ── Izquierda: curvas FFT amplificadas con anotaciones de tonales ─────────────
ax_l = axes[0]
mask = (freqs >= 20) & (freqs <= 8000)
ax_l.semilogx(freqs[mask], fft_raw_db[mask], lw=1.2, color=C_BLUE,
              alpha=.80, label='Sin ponderación')
ax_l.semilogx(freqs[mask], fft_a_db[mask],   lw=1.8, color=C_RED,
              alpha=.90, label='Ponderación A (dBA)')
ax_l.fill_between(freqs[mask], fft_raw_db[mask], fft_a_db[mask],
                  alpha=.10, color=C_RED, label='Diferencia de ponderación')

for f_line in [120, 240, 360, 1000]:
    ax_l.axvline(f_line, color='gray', lw=.7, ls=':', alpha=.6)
    ax_l.text(f_line * 1.05, -78, f'{f_line} Hz', fontsize=7.5, color='gray',
              rotation=90, va='bottom')

ax_l.set_xlim(20, 8000)
ax_l.set_ylim(-85, 5)
ax_l.set_xlabel('Frecuencia (Hz)', fontsize=11, fontweight='bold')
ax_l.set_ylabel('Magnitud (dB)', fontsize=11, fontweight='bold')
ax_l.set_title('Espectro FFT — Componentes tonales identificados\n'
               'Motor diésel 120 Hz (+ armónicos) · Claxon 1 kHz',
               fontsize=10, fontweight='bold', color=C_NAVY)
ax_l.legend(fontsize=9, framealpha=.9)

# ── Derecha: TOB con diferencia de ponderación ────────────────────────────────
ax_r = axes[1]
delta_tob = tob_a - tob_raw
colors_d  = [C_GREEN if d >= 0 else C_RED for d in delta_tob]

ax_r2 = ax_r.twinx()
ax_r.bar(x4 - w4/2, tob_raw, w4, color=C_BLUE,  alpha=.80, label='Sin pond. (dB)',  zorder=3)
ax_r.bar(x4 + w4/2, tob_a,   w4, color=C_RED,   alpha=.75, label='Pond. A (dBA)',    zorder=3)
ax_r2.plot(x4, delta_tob, 'o--', color=C_ORANGE, lw=1.8, ms=6,
           label='ΔdBA = pond. A − sin pond.')
ax_r2.axhline(0, color='gray', lw=.8, ls=':')
ax_r2.set_ylabel('ΔdBA (dif. de ponderación)', fontsize=9, color=C_ORANGE)
ax_r2.tick_params(axis='y', colors=C_ORANGE)
ax_r2.spines['right'].set_visible(True)
ax_r2.spines['right'].set_color(C_ORANGE)

ax_r.set_xticks(x4)
ax_r.set_xticklabels([str(int(f)) for f in FC_TOB], fontsize=9)
ax_r.set_xlabel('Frecuencia central de banda (Hz)', fontsize=11, fontweight='bold')
ax_r.set_ylabel('Nivel (dB)', fontsize=11, fontweight='bold')
ax_r.set_title('Bandas de Tercio de Octava con Diferencia de Ponderación A\n'
               'Atenuación en graves · Leve realce en 1–4 kHz',
               fontsize=10, fontweight='bold', color=C_NAVY)

lines1, labels1 = ax_r.get_legend_handles_labels()
lines2, labels2 = ax_r2.get_legend_handles_labels()
ax_r.legend(lines1 + lines2, labels1 + labels2, fontsize=8.5, framealpha=.9)

fig2.suptitle('Análisis Comparativo — Señal sin Ponderación vs. Ponderación A (IEC 61672)\n'
              'Señal sintética urbana: tráfico + motor diésel + evento impulsivo',
              fontsize=12, fontweight='bold', color=C_NAVY, y=1.02)
fig2.text(0.01, -0.03, NOTE_TEXT, fontsize=7.5, color='gray', style='italic')
plt.tight_layout()
plt.savefig('/home/claude/analisis_espectral_fig2.png', dpi=160, bbox_inches='tight')
plt.close()
print("Fig 2 — Comparativa espectral: OK")

# ==============================================================================
# 9. REPORTE DE CONSOLA
# ==============================================================================
leq_raw = 20 * np.log10(np.sqrt(np.mean(senal_raw**2)) + 1e-12)
leq_a   = 20 * np.log10(np.sqrt(np.mean(senal_a**2))   + 1e-12)

print()
print("=" * 70)
print("  REPORTE DE ANÁLISIS ESPECTRAL — SEÑAL ACÚSTICA SINTÉTICA")
print("=" * 70)
print(f"  fs = {FS} Hz  |  Duración = {DURACION} s  |  N = {N} muestras")
print(f"  Resolución FFT: {FS/N:.4f} Hz/bin")
print(f"  Nivel global RMS sin ponderación : {leq_raw:.2f} dB")
print(f"  Nivel global RMS ponderación A   : {leq_a:.2f} dBA")
print("-" * 70)
print(f"  {'Fc (Hz)':<10} {'Sin pond. (dB)':<20} {'Pond. A (dBA)':<20} {'Δ (dBA)'}")
print("-" * 70)
for fc, r, a in zip(FC_TOB, tob_raw, tob_a):
    print(f"  {fc:<10.1f} {r:<20.2f} {a:<20.2f} {a-r:+.2f}")
print("=" * 70)
