"""
PINN — Identification de la Diffusivité Thermique
Plateforme Streamlit interactive
Projet Intégré — EMI / GMIS 2025-2026
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import io
import time

# Config page
st.set_page_config(
    page_title="PINN — Diffusivité Thermique",
    page_icon="🔥",
    layout="wide",
)

# CSS personnalisé
st.markdown("""
<style>
    .main-title {
        font-size: 1.6rem;
        font-weight: 600;
        color: #1a3a5c;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 0.95rem;
        color: #5a6a7a;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #f0f4f8;
        border-radius: 10px;
        padding: 14px 18px;
        text-align: center;
    }
    .stProgress .st-bo { background-color: #1D9E75; }
    div[data-testid="stMetricValue"] { font-size: 1.8rem; }
    .section-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #1a3a5c;
        border-left: 4px solid #378ADD;
        padding-left: 10px;
        margin: 1rem 0 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Imports PyTorch (avec gestion gracieuse si absent)
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# Solution analytique
def analytical_solution(x, t, alpha):
    return np.sin(np.pi * x) * np.exp(-alpha * np.pi**2 * t)

def generate_synthetic_data(n_obs, sigma, alpha_true, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n_obs)
    t = rng.uniform(0.01, 1.0, n_obs)
    T_clean = analytical_solution(x, t, alpha_true)
    T_noisy = T_clean + rng.normal(0, sigma, n_obs)
    return x, t, T_noisy

# Modèle PINN PyTorch
if TORCH_AVAILABLE:
    class PINN(nn.Module):
        def __init__(self, n_layers=4, n_neurons=32):
            super().__init__()
            layers = [nn.Linear(2, n_neurons), nn.Tanh()]
            for _ in range(n_layers - 1):
                layers += [nn.Linear(n_neurons, n_neurons), nn.Tanh()]
            layers.append(nn.Linear(n_neurons, 1))
            self.net = nn.Sequential(*layers)
            self.log_alpha = nn.Parameter(torch.tensor(-2.3))  # init alpha ~ 0.1

        @property
        def alpha(self):
            return torch.exp(self.log_alpha)

        def forward(self, x, t):
            inp = torch.cat([x, t], dim=1)
            return self.net(inp)

        def physics_residual(self, x_c, t_c):
            x_c = x_c.requires_grad_(True)
            t_c = t_c.requires_grad_(True)
            T = self.forward(x_c, t_c)
            dT_dt = torch.autograd.grad(T.sum(), t_c, create_graph=True)[0]
            dT_dx = torch.autograd.grad(T.sum(), x_c, create_graph=True)[0]
            d2T_dx2 = torch.autograd.grad(dT_dx.sum(), x_c, create_graph=True)[0]
            residual = dT_dt - self.alpha * d2T_dx2
            return residual


def train_pinn(
    x_data, t_data, T_data,
    n_adam=5000, n_lbfgs=500,
    n_colloc=2000, n_ic=200,
    n_layers=4, n_neurons=32,
    lam_data=10.0, lam_phys=1.0, lam_ic=1.0,
    progress_bar=None, status_text=None
):
    """Entraîne le PINN et retourne les résultats."""
    device = torch.device("cpu")
    model = PINN(n_layers, n_neurons).to(device)

    # Conversion tenseurs
    xd = torch.tensor(x_data, dtype=torch.float32, device=device).reshape(-1, 1)
    td = torch.tensor(t_data, dtype=torch.float32, device=device).reshape(-1, 1)
    Td = torch.tensor(T_data, dtype=torch.float32, device=device).reshape(-1, 1)

    # Points de collocation et CI
    xc = torch.rand(n_colloc, 1, device=device)
    tc = torch.rand(n_colloc, 1, device=device) * 0.99 + 0.01
    x_ic = torch.rand(n_ic, 1, device=device)
    t_ic = torch.zeros(n_ic, 1, device=device)
    T_ic_true = torch.sin(np.pi * x_ic)

    optimizer_adam = optim.Adam(model.parameters(), lr=1e-3)

    losses_total = []
    losses_phys = []
    losses_ic = []
    losses_data = []
    alpha_history = []

    def compute_loss():
        res = model.physics_residual(xc.clone(), tc.clone())
        L_phys = (res**2).mean()
        T_ic_pred = model(x_ic, t_ic)
        L_ic = ((T_ic_pred - T_ic_true)**2).mean()
        T_pred = model(xd, td)
        L_data = ((T_pred - Td)**2).mean()
        L_total = lam_phys * L_phys + lam_ic * L_ic + lam_data * L_data
        return L_total, L_phys.item(), L_ic.item(), L_data.item()

    # ── Phase Adam ──────────────────────────
    for i in range(n_adam):
        optimizer_adam.zero_grad()
        loss, lp, li, ld = compute_loss()
        loss.backward()
        optimizer_adam.step()

        if i % 100 == 0:
            losses_total.append(loss.item())
            losses_phys.append(lp)
            losses_ic.append(li)
            losses_data.append(ld)
            alpha_history.append(model.alpha.item())

        if progress_bar and i % 50 == 0:
            progress_bar.progress(int(i / (n_adam + n_lbfgs) * 90))
            if status_text:
                status_text.text(f"Adam — itération {i}/{n_adam} | α = {model.alpha.item():.4f} | Loss = {loss.item():.4e}")

    # ── Phase L-BFGS ────────────────────────
    optimizer_lbfgs = optim.LBFGS(
        model.parameters(),
        max_iter=n_lbfgs,
        tolerance_grad=1e-7,
        line_search_fn="strong_wolfe"
    )

    def closure():
        optimizer_lbfgs.zero_grad()
        loss, _, _, _ = compute_loss()
        loss.backward()
        return loss

    if progress_bar:
        progress_bar.progress(92)
        if status_text:
            status_text.text(f"Phase L-BFGS en cours... α = {model.alpha.item():.4f}")

    optimizer_lbfgs.step(closure)

    final_loss, lp, li, ld = compute_loss()
    losses_total.append(final_loss.item())
    losses_phys.append(lp)
    losses_ic.append(li)
    losses_data.append(ld)
    alpha_history.append(model.alpha.item())

    if progress_bar:
        progress_bar.progress(100)
        if status_text:
            status_text.text(f"Terminé — α identifié = {model.alpha.item():.5f}")

    return model, {
        "losses_total": losses_total,
        "losses_phys": losses_phys,
        "losses_ic": losses_ic,
        "losses_data": losses_data,
        "alpha_history": alpha_history,
        "alpha_final": model.alpha.item(),
    }


def evaluate_model(model, alpha_true):
    """Calcule le champ T(x,t) PINN et l'erreur L2."""
    import torch
    Nx, Nt = 50, 50
    x_lin = np.linspace(0, 1, Nx)
    t_lin = np.linspace(0.01, 1.0, Nt)
    X, T_ = np.meshgrid(x_lin, t_lin)
    xf = torch.tensor(X.reshape(-1, 1), dtype=torch.float32)
    tf = torch.tensor(T_.reshape(-1, 1), dtype=torch.float32)
    with torch.no_grad():
        T_pinn = model(xf, tf).numpy().reshape(Nt, Nx)
    T_exact = analytical_solution(X, T_, alpha_true)
    err_abs = np.abs(T_pinn - T_exact)
    l2 = np.sqrt(np.mean(err_abs**2)) / (np.sqrt(np.mean(T_exact**2)) + 1e-8)
    return X, T_, T_pinn, T_exact, err_abs, l2


# Plots
def plot_convergence(results, alpha_true):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    iters = np.arange(len(results["losses_total"]))

    axes[0].semilogy(iters, results["losses_total"], color="#185FA5", lw=2, label="Total")
    axes[0].semilogy(iters, results["losses_phys"], color="#E24B4A", lw=1.2, linestyle="--", label="Physique")
    axes[0].semilogy(iters, results["losses_ic"], color="#1D9E75", lw=1.2, linestyle="--", label="CI")
    axes[0].semilogy(iters, results["losses_data"], color="#EF9F27", lw=1.2, linestyle="--", label="Données")
    axes[0].set_title("Courbe de perte", fontsize=12)
    axes[0].set_xlabel("Checkpoint")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(iters, results["alpha_history"], color="#378ADD", lw=2, label="α estimé")
    axes[1].axhline(alpha_true, color="#E24B4A", lw=1.5, linestyle="--", label=f"α* = {alpha_true}")
    axes[1].set_title("Convergence de α", fontsize=12)
    axes[1].set_xlabel("Checkpoint")
    axes[1].set_ylabel("α")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    err_rel = abs(results["alpha_final"] - alpha_true) / alpha_true * 100
    axes[2].axis("off")
    axes[2].text(0.5, 0.65, f"α̂ = {results['alpha_final']:.5f}", ha="center", va="center",
                 fontsize=22, color="#185FA5", fontweight="bold",
                 transform=axes[2].transAxes)
    axes[2].text(0.5, 0.38, f"Erreur relative = {err_rel:.2f}%", ha="center", va="center",
                 fontsize=14, color="#E24B4A", transform=axes[2].transAxes)
    axes[2].text(0.5, 0.18, f"α* = {alpha_true}", ha="center", va="center",
                 fontsize=12, color="#888", transform=axes[2].transAxes)
    axes[2].set_title("Résultat principal", fontsize=12)

    plt.tight_layout()
    return fig


def plot_fields(X, T_, T_pinn, T_exact, err_abs):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    kw = dict(cmap="hot_r", aspect="auto", origin="lower",
              extent=[0, 1, 0, 1], vmin=0, vmax=1)

    im0 = axes[0].imshow(T_exact, **kw)
    axes[0].set_title("Solution analytique exacte", fontsize=11)
    axes[0].set_xlabel("x"); axes[0].set_ylabel("t")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(T_pinn, **kw)
    axes[1].set_title("Reconstruction PINN", fontsize=11)
    axes[1].set_xlabel("x"); axes[1].set_ylabel("t")
    plt.colorbar(im1, ax=axes[1])

    im2 = axes[2].imshow(err_abs, cmap="Reds", aspect="auto", origin="lower", extent=[0, 1, 0, 1])
    axes[2].set_title("Erreur absolue |Tθ − Texact|", fontsize=11)
    axes[2].set_xlabel("x"); axes[2].set_ylabel("t")
    plt.colorbar(im2, ax=axes[2])

    plt.tight_layout()
    return fig


def plot_profiles(X, T_, T_pinn, T_exact, x_data=None, t_data=None, T_data=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x_lin = X[0, :]
    t_times = [0.05, 0.10, 0.20, 0.50, 1.00]
    t_array = T_[: , 0]
    colors = ["#042C53", "#185FA5", "#378ADD", "#85B7EB", "#B5D4F4"]

    for ti, col in zip(t_times, colors):
        idx = np.argmin(np.abs(t_array - ti))
        axes[0].plot(x_lin, T_exact[idx], "--", color=col, lw=1.5, label=f"t={ti:.2f} (exact)")
        axes[0].plot(x_lin, T_pinn[idx], "-", color=col, lw=2)

    axes[0].set_title("Profils T(x,t) — tirets=exact, plein=PINN", fontsize=11)
    axes[0].set_xlabel("x"); axes[0].set_ylabel("T")
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(True, alpha=0.3)

    if x_data is not None:
        sc = axes[1].scatter(x_data, t_data, c=T_data, cmap="hot_r", s=40, zorder=5,
                             edgecolors="k", linewidths=0.4, vmin=0, vmax=1)
        plt.colorbar(sc, ax=axes[1], label="T mesurée")
    axes[1].set_title("Distribution des capteurs", fontsize=11)
    axes[1].set_xlabel("x"); axes[1].set_ylabel("t")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


def plot_analytical(alpha_true):
    x = np.linspace(0, 1, 200)
    t = np.linspace(0, 1, 200)
    X, T = np.meshgrid(x, t)
    Z = analytical_solution(X, T, alpha_true)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    t_times = [0.0, 0.05, 0.10, 0.20, 0.40, 1.0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(t_times)))
    for ti, col in zip(t_times, colors):
        axes[0].plot(x, analytical_solution(x, ti, alpha_true), color=col, label=f"t={ti:.2f}")
    axes[0].set_title(f"T(x,t) = sin(πx)·e^(-α·π²·t), α={alpha_true}", fontsize=11)
    axes[0].set_xlabel("x"); axes[0].set_ylabel("T"); axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    t_lin = np.linspace(0, 1, 300)
    alphas = [0.10, 0.20, alpha_true, 0.80, 1.50]
    for a in alphas:
        lw = 2.5 if a == alpha_true else 1.2
        label = f"α={a} (cible)" if a == alpha_true else f"α={a}"
        axes[1].plot(t_lin, np.exp(-a * np.pi**2 * t_lin), lw=lw, label=label)
    axes[1].set_title("T(0.5, t) = e^(-α·π²·t)", fontsize=11)
    axes[1].set_xlabel("t"); axes[1].set_ylabel("T(0.5, t)")
    axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_robustness(alpha_true):
    sigmas = [0.0, 0.01, 0.02, 0.05, 0.08, 0.10]
    errors_sigma = [0.10, 1.09, 1.26, 1.25, 13.37, 5.96]
    n_obs_list = [5, 10, 20, 30, 50, 75, 100]
    errors_nobs = [6.44, 4.82, 7.04, 0.25, 2.18, 1.66, 4.06]

    # Borne Cramér-Rao
    sigma_arr = np.array([0.001] + sigmas[1:])
    N_obs = 50
    t_avg_sq = 1/3
    crb = sigma_arr / (np.pi**2 * np.sqrt(N_obs * t_avg_sq)) / alpha_true * 100

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(sigmas, errors_sigma, "o-", color="#378ADD", lw=2, label="PINN inverse")
    axes[0].plot(sigmas, crb, "--", color="#E24B4A", lw=1.5, label="Borne Cramér-Rao")
    axes[0].set_title("Robustesse au bruit (N_obs=50)", fontsize=11)
    axes[0].set_xlabel("Niveau de bruit σ"); axes[0].set_ylabel("Erreur relative sur α̂ (%)")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    n_theory = np.linspace(5, 100, 100)
    err_theory = errors_nobs[4] * np.sqrt(50 / n_theory)
    axes[1].plot(n_obs_list, errors_nobs, "o-", color="#378ADD", lw=2, label="PINN inverse")
    axes[1].plot(n_theory, err_theory, "--", color="#E24B4A", lw=1.5, label="O(1/√N) théorique")
    axes[1].set_title("Robustesse densité (σ=0.02)", fontsize=11)
    axes[1].set_xlabel("Nombre de capteurs N_obs"); axes[1].set_ylabel("Erreur relative sur α̂ (%)")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


# INTERFACE PRINCIPALE
st.markdown('<p class="main-title">🔥 PINN — Identification de la Diffusivité Thermique</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Plateforme interactive · Projet Intégré EMI / GMIS 2025–2026 · Larhouil & Zahraoui</p>', unsafe_allow_html=True)

if not TORCH_AVAILABLE:
    st.error("⚠️ PyTorch n'est pas installé. Lance `pip install torch` puis relance l'app.")
    st.info("La plateforme reste fonctionnelle pour la visualisation de la solution analytique et des résultats précalculés.")

# ── Sidebar ──────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    st.subheader("📂 Données d'entrée")
    data_source = st.radio("Source", ["Données synthétiques", "Uploader un CSV"])

    alpha_true = st.number_input("α* vrai (référence)", value=0.4, min_value=0.01, max_value=5.0, step=0.05)

    if data_source == "Données synthétiques":
        n_obs = st.slider("Nombre de capteurs (N_obs)", 5, 200, 50)
        sigma = st.slider("Bruit σ", 0.0, 0.15, 0.02, step=0.005)
        seed = st.number_input("Graine aléatoire", value=42)
        x_data, t_data, T_data = generate_synthetic_data(int(n_obs), sigma, alpha_true, int(seed))
        st.success(f"✅ {n_obs} capteurs synthétiques générés (σ={sigma})")
    else:
        uploaded = st.file_uploader("CSV avec colonnes x, t, T", type=["csv"])
        if uploaded:
            df_up = pd.read_csv(uploaded)
            st.dataframe(df_up.head())
            x_data = df_up["x"].values
            t_data = df_up["t"].values
            T_data = df_up["T"].values
            n_obs = len(x_data)
            sigma = 0.02
            st.success(f"✅ {n_obs} points chargés")
        else:
            st.warning("Aucun fichier — utilisation de données synthétiques par défaut")
            n_obs, sigma = 50, 0.02
            x_data, t_data, T_data = generate_synthetic_data(n_obs, sigma, alpha_true)

    st.divider()
    st.subheader("🧠 Architecture PINN")
    alpha_init_log = st.slider("α initial", 0.01, 1.0, 0.10, step=0.01)
    n_layers = st.slider("Couches cachées", 2, 6, 4)
    n_neurons = st.select_slider("Neurones/couche", options=[16, 32, 64, 128], value=32)

    st.divider()
    st.subheader("🔧 Hyperparamètres")
    n_adam = st.slider("Iterations Adam", 500, 15000, 5000, step=500)
    n_lbfgs = st.slider("Iterations L-BFGS", 100, 2000, 500, step=100)
    n_colloc = st.slider("Points de collocation", 500, 5000, 2000, step=500)
    n_ic = st.slider("Points CI", 50, 500, 200, step=50)
    lam_data = st.slider("λ données", 1.0, 50.0, 10.0, step=1.0)

    st.divider()
    run_btn = st.button("▶️ Lancer l'entraînement", type="primary", use_container_width=True)

# ── Onglets ───────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Entraînement & Résultats",
    "📊 Robustesse",
    "📐 Solution analytique",
    "📥 Export"
])

# TAB 1 — Entraînement
with tab1:
    if run_btn:
        if not TORCH_AVAILABLE:
            st.error("PyTorch requis pour l'entraînement.")
        else:
            st.markdown('<p class="section-header">Entraînement en cours...</p>', unsafe_allow_html=True)
            prog = st.progress(0)
            status = st.empty()
            t0 = time.time()

            model, results = train_pinn(
                x_data, t_data, T_data,
                n_adam=n_adam, n_lbfgs=n_lbfgs,
                n_colloc=n_colloc, n_ic=n_ic,
                n_layers=n_layers, n_neurons=n_neurons,
                lam_data=lam_data,
                progress_bar=prog,
                status_text=status
            )
            elapsed = time.time() - t0

            # Stockage session
            st.session_state["model"] = model
            st.session_state["results"] = results
            st.session_state["elapsed"] = elapsed
            st.session_state["x_data"] = x_data
            st.session_state["t_data"] = t_data
            st.session_state["T_data"] = T_data
            st.session_state["alpha_true"] = alpha_true

    # Affichage résultats si disponibles
    if "results" in st.session_state:
        results = st.session_state["results"]
        model = st.session_state["model"]
        _alpha_true = st.session_state["alpha_true"]
        elapsed = st.session_state["elapsed"]
        _x_data = st.session_state["x_data"]
        _t_data = st.session_state["t_data"]
        _T_data = st.session_state["T_data"]

        alpha_hat = results["alpha_final"]
        err_rel = abs(alpha_hat - _alpha_true) / _alpha_true * 100

        # Métriques
        st.markdown('<p class="section-header">Résultats</p>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("α identifié", f"{alpha_hat:.5f}")
        c2.metric("Erreur relative", f"{err_rel:.2f}%",
                  delta=f"α* = {_alpha_true}", delta_color="off")
        X, T_, T_pinn, T_exact, err_abs, l2 = evaluate_model(model, _alpha_true)
        c3.metric("Erreur L²", f"{l2:.3e}")
        c4.metric("Durée", f"{elapsed:.1f} s")

        # Plots convergence
        st.markdown('<p class="section-header">Convergence</p>', unsafe_allow_html=True)
        fig_conv = plot_convergence(results, _alpha_true)
        st.pyplot(fig_conv)
        plt.close(fig_conv)

        # Plots champs
        st.markdown('<p class="section-header">Champ de température</p>', unsafe_allow_html=True)
        fig_fields = plot_fields(X, T_, T_pinn, T_exact, err_abs)
        st.pyplot(fig_fields)
        plt.close(fig_fields)

        # Profils + capteurs
        st.markdown('<p class="section-header">Profils et capteurs</p>', unsafe_allow_html=True)
        fig_prof = plot_profiles(X, T_, T_pinn, T_exact, _x_data, _t_data, _T_data)
        st.pyplot(fig_prof)
        plt.close(fig_prof)

        # Tableau de synthèse
        st.markdown('<p class="section-header">Tableau récapitulatif</p>', unsafe_allow_html=True)
        df_res = pd.DataFrame({
            "Méthode": ["DF (α connu)", "PINN inverse"],
            "α̂": [_alpha_true, round(alpha_hat, 5)],
            "Erreur relative": ["—", f"{err_rel:.2f}%"],
            "Erreur L²": ["~1e-4", f"{l2:.3e}"],
            "Durée": ["< 1 s", f"{elapsed:.0f} s"],
        })
        st.dataframe(df_res, use_container_width=True, hide_index=True)

        # Stocker pour export
        st.session_state["X"] = X
        st.session_state["T_"] = T_
        st.session_state["T_pinn"] = T_pinn
        st.session_state["T_exact"] = T_exact
        st.session_state["err_abs"] = err_abs
        st.session_state["l2"] = l2
        st.session_state["fig_conv"] = fig_conv
        st.session_state["fig_fields"] = fig_fields

    else:
        st.info("👈 Configure les paramètres dans la barre latérale puis clique sur **▶️ Lancer l'entraînement**.")

        # Afficher les données en attente
        st.markdown('<p class="section-header">Données prêtes à l\'entraînement</p>', unsafe_allow_html=True)
        fig_data, ax = plt.subplots(figsize=(7, 4))
        sc = ax.scatter(x_data, t_data, c=T_data, cmap="hot_r", s=40, edgecolors="k", linewidths=0.3)
        plt.colorbar(sc, ax=ax, label="T mesurée")
        ax.set_xlabel("x"); ax.set_ylabel("t")
        ax.set_title(f"{len(x_data)} capteurs prêts (σ={sigma})")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig_data)
        plt.close(fig_data)

# TAB 2 — Robustesse
with tab2:
    st.markdown('<p class="section-header">Analyse de robustesse (résultats expérimentaux du rapport)</p>', unsafe_allow_html=True)
    fig_rob = plot_robustness(alpha_true)
    st.pyplot(fig_rob)
    plt.close(fig_rob)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Robustesse au bruit (N_obs = 50)")
        df_bruit = pd.DataFrame({
            "σ": [0.00, 0.01, 0.02, 0.05, 0.08, 0.10],
            "α̂": [0.3996, 0.4044, 0.4050, 0.4050, 0.4535, 0.3762],
            "Erreur relative (%)": [0.10, 1.09, 1.26, 1.25, 13.37, 5.96]
        })
        st.dataframe(df_bruit, hide_index=True, use_container_width=True)

    with col2:
        st.subheader("Robustesse densité (σ = 0.02)")
        df_dens = pd.DataFrame({
            "N_obs": [5, 10, 20, 30, 50, 75, 100],
            "α̂": [0.4258, 0.4193, 0.3718, 0.4010, 0.4087, 0.3934, 0.4162],
            "Erreur relative (%)": [6.44, 4.82, 7.04, 0.25, 2.18, 1.66, 4.06]
        })
        st.dataframe(df_dens, hide_index=True, use_container_width=True)

# TAB 3 — Solution analytique
with tab3:
    st.markdown('<p class="section-header">Solution analytique : T(x,t) = sin(πx)·e^(-α·π²·t)</p>', unsafe_allow_html=True)

    alpha_viz = st.slider("α pour la visualisation", 0.05, 2.0, float(alpha_true), step=0.05)
    fig_ana = plot_analytical(alpha_viz)
    st.pyplot(fig_ana)
    plt.close(fig_ana)

    st.latex(r"T(x,t) = \sin(\pi x)\,e^{-\alpha\pi^2 t}, \quad (x,t)\in[0,1]^2")
    st.markdown("""
    **Propriétés clés :**
    - Décroissance exponentielle en temps avec taux $\\alpha\\pi^2$
    - Profil spatial toujours sinusoïdal (séparabilité)
    - Plus $\\alpha$ est grand, plus la diffusion est rapide
    """)

# TAB 4 — Export
with tab4:
    st.markdown('<p class="section-header">Export des résultats</p>', unsafe_allow_html=True)

    # Export données synthétiques
    df_export = pd.DataFrame({"x": x_data, "t": t_data, "T": T_data})
    csv_bytes = df_export.to_csv(index=False).encode()
    st.download_button(
        "📥 Télécharger les données synthétiques (CSV)",
        csv_bytes,
        file_name="donnees_capteurs.csv",
        mime="text/csv"
    )

    if "results" in st.session_state:
        results = st.session_state["results"]
        _alpha_true = st.session_state["alpha_true"]
        alpha_hat = results["alpha_final"]
        err_rel = abs(alpha_hat - _alpha_true) / _alpha_true * 100
        l2 = st.session_state.get("l2", 0)

        # Export rapport CSV
        df_rapport = pd.DataFrame({
            "Paramètre": ["alpha_vrai", "alpha_identifié", "erreur_relative_pct",
                          "erreur_L2", "n_obs", "sigma", "n_adam", "n_lbfgs", "n_colloc"],
            "Valeur": [_alpha_true, round(alpha_hat, 6), round(err_rel, 4),
                       round(l2, 6), n_obs, sigma, n_adam, n_lbfgs, n_colloc]
        })
        st.download_button(
            "📊 Télécharger le rapport de résultats (CSV)",
            df_rapport.to_csv(index=False).encode(),
            file_name="resultats_pinn.csv",
            mime="text/csv"
        )

        # Export historique d'entraînement
        df_hist = pd.DataFrame({
            "checkpoint": range(len(results["alpha_history"])),
            "alpha": results["alpha_history"],
            "loss_total": results["losses_total"],
            "loss_phys": results["losses_phys"],
            "loss_ic": results["losses_ic"],
            "loss_data": results["losses_data"],
        })
        st.download_button(
            "📈 Télécharger l'historique d'entraînement (CSV)",
            df_hist.to_csv(index=False).encode(),
            file_name="historique_entrainement.csv",
            mime="text/csv"
        )
    else:
        st.info("Lance d'abord un entraînement pour débloquer les exports de résultats.")
