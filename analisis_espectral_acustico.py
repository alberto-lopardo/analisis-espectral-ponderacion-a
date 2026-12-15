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

import os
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

# Las figuras se guardan junto al script (funciona en cualquier equipo)
_OUT = os.path.dirname(os.path.abspath(__file__))


# ── Paleta ─────────────────────────────────────────────────────────────────────────────────────────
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

# ── Señal compuesta + normalización ──────────────────────────────────────────────────────────────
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

# ── Panel 1: Dominio temporal ──────────────────────────────────────────────────────────────────────────────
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

# ── Panel 2: Espectrograma ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────