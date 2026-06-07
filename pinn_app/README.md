# PINN — Plateforme Streamlit
## Identification de la Diffusivité Thermique par Problème Inverse PINN

**Projet Intégré — EMI / GMIS 2025–2026**
Larhouil Abderrahmane & Zahraoui Issam
Encadré par M. Lamrani Youssef

---

## Installation et lancement

### 1. Créer un environnement virtuel (recommandé)
```bash
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
```

### 2. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 3. Lancer l'application
```bash
streamlit run app.py
```

L'app s'ouvre automatiquement dans ton navigateur sur `http://localhost:8501`

---

## Fonctionnalités

| Onglet | Contenu |
|--------|---------|
| **Entraînement & Résultats** | Upload CSV ou données synthétiques → entraînement PINN → convergence de α, champ T(x,t), carte d'erreur |
| **Robustesse** | Graphiques bruit/densité avec borne Cramér-Rao (résultats du rapport) |
| **Solution analytique** | Visualisation interactive de T(x,t) = sin(πx)e^{-α π² t} |
| **Export** | Téléchargement CSV des données, résultats, historique d'entraînement |

## Format CSV pour upload

```
x,t,T
0.23,0.15,0.412
0.87,0.43,0.053
...
```

---

## Architecture PINN

- MLP tanh : 2 → [32×4] → 1
- Paramètre entraînable : log(α) (garantit α > 0)
- Loss : L = L_phys + L_CI + λ·L_data
- Optimisation : Adam (5000 iter) → L-BFGS (500 iter)

---

## Résultat principal (rapport)

| Méthode | α̂ | Erreur relative | Erreur L² |
|---------|------|----------------|-----------|
| PINN inverse (σ=0.02, 50 pts) | **0.4060** | **1.50%** | 3.98×10⁻² |
