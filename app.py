import streamlit as st
import yfinance as yf
import numpy as np
import matplotlib.pyplot as plt

st.title("Simulateur de Monte Carlo")

# Barre latérale pour tes paramètres
titres_input = st.sidebar.text_input("Titres (séparés par une virgule)", "SPY, QQQ")
poids_input = st.sidebar.text_input("Poids (doit égaler 1)", "0.6, 0.4")
capital_depart = st.sidebar.number_input("Capital de départ ($)", value=10000, step=1000)
annees = st.sidebar.slider("Horizon (années)", 1, 30, 10)
simulations = st.sidebar.slider("Nombre de scénarios", 100, 5000, 1000, step=100)

if st.sidebar.button("Lancer la simulation"):
    titres = [t.strip().upper() for t in titres_input.split(",")]
    poids = [float(p.strip()) for p in poids_input.split(",")]

    if len(titres) != len(poids) or not np.isclose(sum(poids), 1.0):
        st.error("Le nombre de poids doit correspondre aux titres et leur somme doit égaler 1.")
    else:
        with st.spinner("Téléchargement des données et calcul..."):
            donnees = yf.download(titres, period="10y", progress=False)['Close']
            if len(titres) == 1:
                rendement_portefeuille = donnees.pct_change().dropna()
            else:
                donnees = donnees[titres]
                rendement_portefeuille = donnees.pct_change().dropna().dot(poids)

            jours_bourse = 252 * annees
            tirages = np.random.choice(rendement_portefeuille, size=(jours_bourse, simulations), replace=True)
            trajectoires = capital_depart * np.cumprod(1 + tirages, axis=0)
            valeurs_finales = trajectoires[-1]

            col1, col2, col3 = st.columns(3)
            col1.metric("Pire 5 %", f"{np.percentile(valeurs_finales, 5):,.0f} $")
            col2.metric("Médiane", f"{np.percentile(valeurs_finales, 50):,.0f} $")
            col3.metric("Meilleur 5 %", f"{np.percentile(valeurs_finales, 95):,.0f} $")

            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(trajectoires[:, :100], color='steelblue', alpha=0.15)
            ax.plot(np.median(trajectoires, axis=1), color='orange', linewidth=2.5, label='Médiane')
            ax.set_title(f"Monte Carlo ({annees} ans) - {', '.join(titres)}")
            ax.set_xlabel("Jours de bourse")
            ax.set_ylabel("Valeur ($)")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
