import matplotlib.pyplot as plt
import pandas as pd 
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.tsa.seasonal import STL

# Carregar dataset
df = pd.read_csv("MSACSRNSA.csv", parse_dates=["observation_date"])
df.set_index("observation_date", inplace=True)
df = df.asfreq("MS")  # Define frequência mensal de início de mês
y = df["MSACSRNSA"]

print("--- Primeiras Linhas ---")
print(y.head())

print("\n--- Valores em Falta ---")
print(f"Total de missing values: {y.isna().sum()}")

# Grafico 1: Time Plot (P1, P2 e P4)
plt.figure(figsize=(10, 4))
plt.plot(y, color="navy")
plt.title("Monthly Supply of Houses in US (MSACSRNSA)")
plt.xlabel("Data")
plt.ylabel("Meses de Oferta")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Grafico 2: ACF Plot (P5, P6 e P8)
fig, ax = plt.subplots(figsize=(10, 4))
plot_acf(y.dropna(), lags=36, ax=ax)
plt.title("Autocorrelation Function (ACF) - Lags 1 a 36")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Grafico 3: Lag Plots (P7 e P8)
fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
for i, lag in enumerate([1, 2, 6, 12]):
  pd.plotting.lag_plot(y, lag=lag, ax=axes[i], c="steelblue", alpha=0.6)
  axes[i].set_title(f"Lag {lag}")
  axes[i].grid(True, alpha=0.3)
plt.suptitle("Lag Plots")
plt.tight_layout()
plt.show()

# Grafico 4: STL Decomposition (P9)
stl = STL(y, seasonal=13).fit()
res = stl.plot()
res.set_size_inches(10, 6)
plt.suptitle("Decomposição STL", y=1.02)
plt.tight_layout()
plt.show()

