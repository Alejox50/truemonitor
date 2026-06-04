"""
TrueMonitor — Aplicación Web Streamlit
Sistema de detección de resonancias en soportes de monitores

Autores: Alejandro Rodas, Sofia Marin, Mateo Cañon
Universidad de San Buenaventura
"""

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch, find_peaks, butter, filtfilt
from scipy.io import wavfile
import pandas as pd
import io
import warnings
warnings.filterwarnings("ignore")

# ── Paleta de colores ──────────────────────────────────────────────────────────
C_MONITOR = "#2196F3"
C_DECOUPL = "#FF9800"
C_SURFACE = "#4CAF50"
C_TRANS   = "#E91E63"
C_H       = "#9C27B0"
DARK_BG   = "#0D0D0D"
PANEL_BG  = "#1A1A1A"
GRID_COL  = "#2A2A2A"
TEXT_COL  = "#E0E0E0"


def set_style():
    plt.rcParams.update({
        "figure.facecolor":  DARK_BG,
        "axes.facecolor":    PANEL_BG,
        "axes.edgecolor":    GRID_COL,
        "axes.labelcolor":   TEXT_COL,
        "axes.titlecolor":   TEXT_COL,
        "xtick.color":       TEXT_COL,
        "ytick.color":       TEXT_COL,
        "grid.color":        GRID_COL,
        "grid.linewidth":    0.6,
        "legend.facecolor":  PANEL_BG,
        "legend.edgecolor":  GRID_COL,
        "legend.labelcolor": TEXT_COL,
        "text.color":        TEXT_COL,
        "font.family":       "monospace",
        "font.size":         9,
    })


# ═══════════════════════════════════════════════════════════════════════════════
# ADQUISICIÓN
# ═══════════════════════════════════════════════════════════════════════════════

def generar_senal_sintetica(fs=44100, duracion=2.0, freq_resonancia=120.0, amortiguamiento=0.05):
    t = np.linspace(0, duracion, int(fs * duracion), endpoint=False)
    N = len(t)

    def ruido_rosa(n):
        blanco = np.random.randn(n)
        fft_b  = np.fft.rfft(blanco)
        f      = np.fft.rfftfreq(n)
        f[0]   = 1e-10
        return np.fft.irfft(fft_b / np.sqrt(f), n)

    base     = ruido_rosa(N) * 0.5
    monitor  = (base
                + 0.8  * np.sin(2*np.pi*freq_resonancia*t)
                + 0.3  * np.sin(2*np.pi*freq_resonancia*2*t)
                + 0.15 * np.sin(2*np.pi*80*t))
    desacople = (base*0.6
                 + 1.1 * np.sin(2*np.pi*freq_resonancia*t)
                 + 0.1 * np.sin(2*np.pi*freq_resonancia*2*t)
                 + ruido_rosa(N)*0.1)
    superficie = (base*0.3
                  + 0.4  * np.sin(2*np.pi*freq_resonancia*t)
                  + 0.05 * np.sin(2*np.pi*freq_resonancia*2*t)
                  + ruido_rosa(N)*0.05)
    return t, monitor, desacople, superficie, fs


def cargar_wav_bytes(uploaded):
    if uploaded is None:
        return None, None
    fs, data = wavfile.read(io.BytesIO(uploaded.read()))
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(float) / np.iinfo(data.dtype).max
    else:
        data = data.astype(float)
    if data.ndim > 1:
        data = data[:, 0]
    return fs, data


# ═══════════════════════════════════════════════════════════════════════════════
# PROCESAMIENTO
# ═══════════════════════════════════════════════════════════════════════════════

def calcular_fft(senal, fs):
    X     = np.fft.rfft(senal)
    freqs = np.fft.rfftfreq(len(senal), d=1.0/fs)
    return freqs, np.abs(X), X


def calcular_psd(senal, fs, nperseg=1024):
    return welch(senal, fs=fs, nperseg=nperseg)


def filtro_pasabanda(senal, fs, f_low=20, f_high=500):
    nyq    = fs / 2
    f_high = min(f_high, nyq - 1)
    b, a   = butter(4, [max(f_low, 1)/nyq, f_high/nyq], btype='band')
    return filtfilt(b, a, senal)


# ═══════════════════════════════════════════════════════════════════════════════
# ANÁLISIS
# ═══════════════════════════════════════════════════════════════════════════════

def transmisibilidad(mag_sal, mag_ent, eps=1e-12):
    return mag_sal / (mag_ent + eps)


def funcion_transferencia_dB(X_sal, X_ent, eps=1e-12):
    H = X_sal / (X_ent + eps)
    return 20*np.log10(np.abs(H) + eps), np.angle(H)


def detectar_resonancias(freqs, magnitud, n_picos=5, f_min=20, f_max=500):
    mask  = (freqs >= f_min) & (freqs <= f_max)
    f_r, m_r = freqs[mask], magnitud[mask]
    picos, props = find_peaks(m_r, height=np.max(m_r)*0.1, distance=10)
    if len(picos) == 0:
        return np.array([]), np.array([])
    idx = np.argsort(props["peak_heights"])[::-1][:n_picos]
    return f_r[picos[idx]], m_r[picos[idx]]


def factor_aislamiento(T):
    return (1.0 - T) * 100.0


def frecuencia_natural_teorica(k, m):
    return (1 / (2*np.pi)) * np.sqrt(k / m)


# ═══════════════════════════════════════════════════════════════════════════════
# SIMULACIÓN 2-GDL (diferencias finitas)
# ═══════════════════════════════════════════════════════════════════════════════

def simular_2gdl(m1=2.0, m2=5.0, k=8000.0, c=20.0,
                 fs=44100, duracion=0.3, tipo="barrido"):
    dt = 1.0 / fs
    N  = int(fs * duracion)
    t  = np.arange(N) * dt

    if tipo == "barrido":
        F = np.sin(2*np.pi*(20 + 480*t/duracion)*t)
    elif tipo == "ruido":
        np.random.seed(0); F = np.random.randn(N)
    elif tipo == "impulso":
        F = np.zeros(N); F[int(0.01*fs)] = 1000.0
    else:  # armonica
        F = np.sin(2*np.pi*frecuencia_natural_teorica(k, m1)*t)

    x1, x2 = np.zeros(N), np.zeros(N)
    for n in range(1, N-1):
        dx1 = (x1[n] - x2[n])
        ax1 = (F[n] - c*dx1/dt - c*(x1[n]-x1[n-1])/dt - k*dx1) / m1
        ax2 = (c*dx1/dt + k*dx1 - c*(x2[n]-x2[n-1])/dt) / m2
        x1[n+1] = 2*x1[n] - x1[n-1] + ax1*dt**2
        x2[n+1] = 2*x2[n] - x2[n-1] + ax2*dt**2
    return t, x1, x2


# ═══════════════════════════════════════════════════════════════════════════════
# STREAMLIT UI
# ═══════════════════════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="TrueMonitor",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stTabs [data-baseweb="tab"] { font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)

st.title("🔊 TrueMonitor")
st.caption("Sistema de detección de resonancias en soportes de monitores  ·  Universidad de San Buenaventura  ·  Rodas · Marin · Cañon")

# ── Variables WAV (se sobreescriben en sidebar si modo=WAV) ───────────────────
wav_mon = wav_dec = wav_sup = None

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuración")

    modo = st.radio("Fuente de señal", ["Sintética", "Archivos WAV"], horizontal=True)

    if modo == "Sintética":
        st.subheader("Parámetros sintéticos")
        freq_res = st.slider("Frecuencia de resonancia [Hz]", 20, 400, 120, 5)
        duracion = st.slider("Duración [s]", 0.5, 5.0, 2.0, 0.5)
        fs_sint  = st.selectbox("Frecuencia de muestreo",
                                [22050, 44100], index=1,
                                format_func=lambda x: f"{x} Hz")
        amort    = st.slider("Amortiguamiento", 0.01, 0.30, 0.05, 0.01)
    else:
        st.subheader("Cargar archivos WAV")
        wav_mon = st.file_uploader("Sensor Monitor",    type=["wav"])
        wav_dec = st.file_uploader("Sensor Desacople",  type=["wav"])
        wav_sup = st.file_uploader("Sensor Superficie", type=["wav"])

    st.divider()
    st.subheader("🔧 Simulación 2-GDL")
    m1       = st.number_input("Masa monitor m₁ [kg]",        0.5,  20.0,   2.0, 0.5)
    m2       = st.number_input("Masa soporte m₂ [kg]",        1.0,  50.0,   5.0, 1.0)
    k_spring = st.number_input("Rigidez k [N/m]",           100.0, 50000.0, 8000.0, 500.0)
    c_damp   = st.number_input("Amortiguamiento c [N·s/m]",   1.0,  500.0,  20.0, 5.0)
    tipo_exc = st.selectbox("Tipo de excitación",
                            ["barrido", "ruido", "impulso", "armonica"])

    st.divider()
    n_picos = st.slider("Picos a detectar", 1, 10, 5)
    F_MAX   = st.slider("Frecuencia máx a mostrar [Hz]", 100, 1000, 500, 50)

    run_btn = st.button("▶  Analizar", type="primary", use_container_width=True)

# ── Pipeline de análisis ───────────────────────────────────────────────────────
trigger = run_btn or ("res" not in st.session_state)

if trigger:
    with st.spinner("Procesando señales…"):
        np.random.seed(42)

        # 1. Adquisición
        if modo == "Sintética":
            t, a_m, a_d, a_s, fs = generar_senal_sintetica(
                fs=fs_sint, duracion=duracion,
                freq_resonancia=freq_res, amortiguamiento=amort)
            fuente_label = f"Sintética  |  f_res={freq_res} Hz  |  fs={fs} Hz"
        else:
            if wav_mon is not None:
                fs, a_m = cargar_wav_bytes(wav_mon)
                N = len(a_m)
                t = np.arange(N) / fs
                if wav_dec is not None:
                    _, a_d = cargar_wav_bytes(wav_dec)
                else:
                    a_d = a_m * 0.7 + np.random.randn(N) * 0.05
                if wav_sup is not None:
                    _, a_s = cargar_wav_bytes(wav_sup)
                else:
                    a_s = a_m * 0.35 + np.random.randn(N) * 0.02
                N = min(len(a_m), len(a_d), len(a_s))
                t, a_m, a_d, a_s = t[:N], a_m[:N], a_d[:N], a_s[:N]
                fuente_label = f"WAV  |  fs={fs} Hz  |  N={N} muestras"
            else:
                st.warning("No se cargó archivo WAV. Usando señal sintética de demo.")
                t, a_m, a_d, a_s, fs = generar_senal_sintetica(freq_resonancia=120)
                fuente_label = "Sintética (demo)  |  f_res=120 Hz  |  fs=44100 Hz"

        # 2. Filtrar pasabanda 20–500 Hz
        a_m = filtro_pasabanda(a_m, fs)
        a_d = filtro_pasabanda(a_d, fs)
        a_s = filtro_pasabanda(a_s, fs)

        # 3. FFT y PSD
        freqs, mag_m, X_m = calcular_fft(a_m, fs)
        freqs, mag_d, X_d = calcular_fft(a_d, fs)
        freqs, mag_s, X_s = calcular_fft(a_s, fs)
        f_psd, psd_m = calcular_psd(a_m, fs)
        f_psd, psd_s = calcular_psd(a_s, fs)

        # 4. Detección de resonancias
        res_freqs, res_mags = detectar_resonancias(freqs, mag_s, n_picos=n_picos)

        # 5. Simulación
        t_sim, x1_sim, x2_sim = simular_2gdl(
            m1=m1, m2=m2, k=k_spring, c=c_damp,
            fs=min(fs, 44100), duracion=0.3, tipo=tipo_exc)

        st.session_state["res"] = dict(
            t=t, a_m=a_m, a_d=a_d, a_s=a_s, fs=fs,
            freqs=freqs, mag_m=mag_m, mag_d=mag_d, mag_s=mag_s,
            X_m=X_m, X_s=X_s,
            f_psd=f_psd, psd_m=psd_m, psd_s=psd_s,
            res_freqs=res_freqs, res_mags=res_mags,
            t_sim=t_sim, x1_sim=x1_sim, x2_sim=x2_sim,
            fuente_label=fuente_label,
            F_MAX=F_MAX, k_spring=k_spring, m1=m1, tipo_exc=tipo_exc,
        )

# ── Mostrar resultados ─────────────────────────────────────────────────────────
if "res" not in st.session_state:
    st.info("Configura los parámetros en el panel lateral y pulsa **▶ Analizar**.")
    st.stop()

r = st.session_state["res"]

# Extraer variables
t, a_m, a_d, a_s, fs = r["t"], r["a_m"], r["a_d"], r["a_s"], r["fs"]
freqs = r["freqs"]
mag_m, mag_d, mag_s = r["mag_m"], r["mag_d"], r["mag_s"]
X_m, X_s = r["X_m"], r["X_s"]
f_psd, psd_m, psd_s = r["f_psd"], r["psd_m"], r["psd_s"]
res_freqs, res_mags = r["res_freqs"], r["res_mags"]
t_sim, x1_sim, x2_sim = r["t_sim"], r["x1_sim"], r["x2_sim"]
F_MAX = r["F_MAX"]

mask    = freqs <= F_MAX
mask_20 = (freqs >= 20) & (freqs <= F_MAX)

fn_teo = frecuencia_natural_teorica(r["k_spring"], r["m1"])

set_style()

# ── Métricas ──────────────────────────────────────────────────────────────────
st.caption(f"**Fuente:** {r['fuente_label']}")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("f_n teórica",      f"{fn_teo:.1f} Hz")
c2.metric("Picos detectados", len(res_freqs))
c3.metric("Muestras",         f"{len(a_m):,}")
c4.metric("fs señal",         f"{fs} Hz")
c5.metric("Rango análisis",   f"20 – {F_MAX} Hz")

st.divider()

# ── Tabs ───────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📡 Señales temporales",
    "📊 Espectros FFT + PSD",
    "🔀 Transmisibilidad",
    "🎯 Resonancias",
    "⚙️ Simulación 2-GDL",
])

# ─────────────────────────────────────────────────────────────────────────────
# Tab 1 — Señales temporales
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    t_max_ms = min(50.0, t[-1]*1000)
    mask_t   = t*1000 <= t_max_ms

    fig, axes = plt.subplots(3, 1, figsize=(12, 7), facecolor=DARK_BG, sharex=True)
    fig.suptitle("Señales de aceleración — dominio temporal", color=TEXT_COL, fontsize=12)

    for ax, sig, color, label in zip(
        axes,
        [a_m, a_d, a_s],
        [C_MONITOR, C_DECOUPL, C_SURFACE],
        ["Monitor", "Desacople", "Superficie"],
    ):
        ax.plot(t[mask_t]*1000, sig[mask_t], color=color, lw=0.7)
        ax.set_ylabel(label, color=color, fontsize=9)
        ax.grid(True)

    axes[-1].set_xlabel("Tiempo [ms]")
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.caption(f"Mostrando primeros {t_max_ms:.0f} ms de {t[-1]*1000:.0f} ms totales.")

# ─────────────────────────────────────────────────────────────────────────────
# Tab 2 — Espectros FFT + PSD
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    col_fft, col_psd = st.columns([3, 1])

    with col_fft:
        fig, ax = plt.subplots(figsize=(10, 5), facecolor=DARK_BG)
        ax.semilogy(freqs[mask], mag_m[mask], color=C_MONITOR, lw=1.2, label="Monitor")
        ax.semilogy(freqs[mask], mag_d[mask], color=C_DECOUPL, lw=1.2, label="Desacople")
        ax.semilogy(freqs[mask], mag_s[mask], color=C_SURFACE, lw=1.2, label="Superficie")
        colores_pico = ["#FF5252", "#FF9800", "#FFEB3B", "#E040FB", "#00E5FF"]
        for i, (fr, fm) in enumerate(zip(res_freqs, res_mags)):
            col = colores_pico[i % len(colores_pico)]
            ax.axvline(fr, color=col, lw=0.9, linestyle="--", alpha=0.7)
            ax.annotate(f"{fr:.0f} Hz", xy=(fr, fm),
                        xytext=(fr+6, fm*1.6), color=col, fontsize=7,
                        arrowprops=dict(arrowstyle="->", color=col, lw=0.6))
        ax.set_title("Espectro de Aceleración — 3 Puntos de Medición")
        ax.set_xlabel("Frecuencia [Hz]")
        ax.set_ylabel("|A(f)| [u.a.]")
        ax.legend(fontsize=8); ax.grid(True); ax.set_xlim(0, F_MAX)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with col_psd:
        fig, ax = plt.subplots(figsize=(5, 5), facecolor=DARK_BG)
        mp = f_psd <= F_MAX
        ax.semilogy(f_psd[mp], psd_m[mp], color=C_MONITOR, lw=1.2, label="Monitor")
        ax.semilogy(f_psd[mp], psd_s[mp], color=C_SURFACE, lw=1.2, label="Superficie")
        ax.set_title("PSD — Welch")
        ax.set_xlabel("Frecuencia [Hz]")
        ax.set_ylabel("PSD [(u.a.)²/Hz]")
        ax.legend(fontsize=8); ax.grid(True); ax.set_xlim(0, F_MAX)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
# Tab 3 — Transmisibilidad, H(f), I(f)
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    T_ms = transmisibilidad(mag_s[mask], mag_m[mask])
    T_md = transmisibilidad(mag_d[mask], mag_m[mask])
    T_ds = transmisibilidad(mag_s[mask], mag_d[mask])
    H_dB, _ = funcion_transferencia_dB(X_s[mask], X_m[mask])
    I_f  = factor_aislamiento(T_ms)
    f_x  = freqs[mask]

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), facecolor=DARK_BG)
    fig.suptitle("Análisis de Transmisibilidad y Aislamiento", color=TEXT_COL, fontsize=12)

    # Transmisibilidad
    ax = axes[0]
    ax.plot(f_x, T_ms, color=C_TRANS,   lw=1.4, label="T total  (mon→sup)")
    ax.plot(f_x, T_md, color=C_DECOUPL, lw=1.0, ls="--", label="T parcial (mon→dec)")
    ax.plot(f_x, T_ds, color=C_SURFACE, lw=1.0, ls=":",  label="T parcial (dec→sup)")
    ax.axhline(1, color="white", lw=0.6, ls="--", alpha=0.4)
    ax.fill_between(f_x, 1, T_ms, where=T_ms>1, alpha=0.15, color="#FF5252", label="Amplificación")
    ax.fill_between(f_x, T_ms, 1, where=T_ms<1, alpha=0.15, color="#4CAF50", label="Atenuación")
    ax.set_title("Transmisibilidad T(f) = |A_salida| / |A_entrada|")
    ax.set_ylabel("T(f) [adim.]")
    ax.legend(fontsize=7, ncol=3); ax.grid(True); ax.set_xlim(0, F_MAX); ax.set_ylim(bottom=0)

    # Función de transferencia
    ax = axes[1]
    ax.plot(f_x, H_dB, color=C_H, lw=1.2)
    ax.axhline(0, color="white", lw=0.5, ls="--", alpha=0.4)
    ax.set_title("Función de Transferencia |H(f)| = |A_sup / A_mon|  [dB]")
    ax.set_ylabel("H [dB]"); ax.grid(True); ax.set_xlim(0, F_MAX)

    # Factor de aislamiento
    ax = axes[2]
    ax.plot(f_x, I_f, color="#FFD600", lw=1.3)
    ax.axhline(0,   color="white", lw=0.5, ls="--", alpha=0.4)
    ax.axhline(100, color="white", lw=0.5, ls="--", alpha=0.4)
    ax.fill_between(f_x, 0,   I_f, where=I_f>0, alpha=0.2, color="#FFD600")
    ax.fill_between(f_x, I_f, 0,   where=I_f<0, alpha=0.2, color="#FF5252")
    ax.set_title("Factor de Aislamiento  I(f) = (1 − T(f)) × 100  [%]")
    ax.set_xlabel("Frecuencia [Hz]")
    ax.set_ylabel("I(f) [%]"); ax.grid(True); ax.set_xlim(0, F_MAX)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# ─────────────────────────────────────────────────────────────────────────────
# Tab 4 — Resonancias
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.subheader(f"Frecuencias resonantes detectadas: {len(res_freqs)}")
    st.info(f"**f_n teórica** = (1/2π)√(k/m₁) = **{fn_teo:.2f} Hz**")

    if len(res_freqs) > 0:
        mask_20_500 = (freqs >= 20) & (freqs <= 500)
        T_total     = transmisibilidad(mag_s[mask_20_500], mag_m[mask_20_500])
        f_band      = freqs[mask_20_500]

        filas = []
        for i, (fr, fm) in enumerate(zip(res_freqs, res_mags)):
            idx = np.argmin(np.abs(f_band - fr))
            T_r = T_total[idx]
            I_r = factor_aislamiento(T_r)
            filas.append({
                "Pico": f"f{i+1}",
                "Frecuencia [Hz]": round(float(fr), 1),
                "Transmisibilidad T": round(float(T_r), 4),
                "Aislamiento I [%]": round(float(I_r), 1),
                "Estado": "⚠️ AMPLIFICACIÓN" if T_r > 1 else "✅ ATENUACIÓN",
            })

        df = pd.DataFrame(filas)
        st.dataframe(df, use_container_width=True, hide_index=True)

        colores_pico = ["#FF5252", "#FF9800", "#FFEB3B", "#E040FB", "#00E5FF"]
        fig, ax = plt.subplots(figsize=(12, 5), facecolor=DARK_BG)
        ax.semilogy(freqs[mask_20], mag_m[mask_20], color=C_MONITOR, lw=1.3, label="Monitor (entrada)")
        ax.semilogy(freqs[mask_20], mag_s[mask_20], color=C_SURFACE, lw=1.3, label="Superficie (salida)")
        for i, (fr, fm) in enumerate(zip(res_freqs, res_mags)):
            col = colores_pico[i % len(colores_pico)]
            ax.axvline(fr, color=col, lw=1.0, ls="--", alpha=0.85)
            ax.scatter([fr], [fm], color=col, zorder=5, s=50)
            ax.text(fr+3, fm*1.6, f"f{i+1}={fr:.1f} Hz",
                    color=col, fontsize=8, fontweight="bold")
        ax.set_title("Espectro con resonancias marcadas")
        ax.set_xlabel("Frecuencia [Hz]"); ax.set_ylabel("|A(f)| [u.a.]")
        ax.legend(); ax.grid(True); ax.set_xlim(20, F_MAX)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
    else:
        st.warning("No se detectaron resonancias en el rango especificado.")

# ─────────────────────────────────────────────────────────────────────────────
# Tab 5 — Simulación 2-GDL
# ─────────────────────────────────────────────────────────────────────────────
with tab5:
    st.info(
        f"**Frecuencia natural teórica:** f_n = (1/2π)√(k/m₁) = **{fn_teo:.2f} Hz** "
        f"  |  k = {r['k_spring']} N/m  |  m₁ = {r['m1']} kg  |  Excitación: **{r['tipo_exc']}**"
    )

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), facecolor=DARK_BG)
    fig.suptitle(f"Simulación 2-GDL — Excitación: {r['tipo_exc']}", color=TEXT_COL, fontsize=12)

    t_ms = t_sim * 1000
    axes[0].plot(t_ms, x1_sim, color=C_MONITOR, lw=0.8, label="Monitor x₁(t)")
    axes[0].plot(t_ms, x2_sim, color=C_SURFACE, lw=0.8, label="Soporte  x₂(t)")
    axes[0].set_title("Respuesta temporal — Desplazamiento")
    axes[0].set_ylabel("Desplazamiento [m]")
    axes[0].legend(); axes[0].grid(True); axes[0].set_xlim(0, t_ms[-1])

    # Espectro de simulación
    fs_sim    = len(t_sim) / t_sim[-1] if t_sim[-1] > 0 else 44100
    f_sim, mag_x1, _ = calcular_fft(x1_sim, fs_sim)
    f_sim, mag_x2, _ = calcular_fft(x2_sim, fs_sim)
    ms = f_sim <= F_MAX
    axes[1].semilogy(f_sim[ms], mag_x1[ms], color=C_MONITOR, lw=1.0, label="Monitor x₁(f)")
    axes[1].semilogy(f_sim[ms], mag_x2[ms], color=C_SURFACE, lw=1.0, label="Soporte  x₂(f)")
    axes[1].axvline(fn_teo, color="#FFD600", lw=1.5, ls="--",
                    label=f"f_n = {fn_teo:.1f} Hz")
    axes[1].set_title("Espectro de la respuesta simulada")
    axes[1].set_xlabel("Frecuencia [Hz]"); axes[1].set_ylabel("|X(f)|")
    axes[1].legend(); axes[1].grid(True); axes[1].set_xlim(0, F_MAX)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
