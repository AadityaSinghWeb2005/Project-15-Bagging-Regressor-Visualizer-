import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import BaggingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Page Config
st.set_page_config(page_title="Bagging Regressor Visualizer", layout="wide")
st.title("📈 Bagging Regressor: Smoothing the Noise")

# --- Sidebar Controls ---
st.sidebar.header("Model Parameters")
estimator_choice = st.sidebar.selectbox("Base Estimator", ("Decision Tree", "KNN", "SVM"))

# Map choice
if estimator_choice == "Decision Tree":
    base_model = DecisionTreeRegressor()
elif estimator_choice == "KNN":
    base_model = KNeighborsRegressor()
else:
    base_model = SVR()

n_estimators = st.sidebar.slider("Number of Estimators", 1, 100, 20)
max_samples = st.sidebar.slider("Max Samples (fraction)", 0.1, 1.0, 0.8)
bootstrap = st.sidebar.checkbox("Bootstrap Samples", value=True)
bootstrap_features = st.sidebar.checkbox("Bootstrap Features", value=False)

# --- Data Generation (1D for visualization) ---
np.random.seed(42)
X = np.sort(5 * np.random.rand(200, 1), axis=0)
y = np.sin(X).ravel() + np.random.normal(0, 0.2, X.shape[0]) # Sine wave + Noise

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Training ---
# 1. Single Regressor
single_reg = base_model
single_reg.fit(X_train, y_train)
y_pred_single = single_reg.predict(X_test)

# 2. Bagging Regressor
bagging_reg = BaggingRegressor(
    estimator=base_model,
    n_estimators=n_estimators,
    max_samples=max_samples,
    bootstrap=bootstrap,
    bootstrap_features=bootstrap_features,
    random_state=42
)
bagging_reg.fit(X_train, y_train)
y_pred_bagging = bagging_reg.predict(X_test)

# --- Performance Comparison ---
col1, col2 = st.columns(2)

# Single Metrics
mse_s = mean_squared_error(y_test, y_pred_single)
r2_s = r2_score(y_test, y_pred_single)
col1.subheader(f"Single {estimator_choice}")
col1.write(f"**R² Score:** {r2_s:.3f}")
col1.write(f"**MSE:** {mse_s:.3f}")

# Bagging Metrics
mse_b = mean_squared_error(y_test, y_pred_bagging)
r2_b = r2_score(y_test, y_pred_bagging)
col2.subheader(f"Bagging Ensemble")
col2.write(f"**R² Score:** {r2_b:.3f}")
col2.write(f"**MSE:** {mse_b:.3f}")

# --- Visualization ---
X_plot = np.linspace(0, 5, 500)[:, np.newaxis]
y_plot_single = single_reg.predict(X_plot)
y_plot_bagging = bagging_reg.predict(X_plot)

fig, ax = plt.subplots(1, 2, figsize=(15, 6), sharey=True)

# Plot Single
ax[0].scatter(X, y, s=20, edgecolor="black", c="darkorange", label="Data")
ax[0].plot(X_plot, y_plot_single, color="cornflowerblue", label="Prediction", linewidth=2)
ax[0].set_title(f"Single {estimator_choice} Regression")
ax[0].legend()

# Plot Bagging
ax[1].scatter(X, y, s=20, edgecolor="black", c="darkorange", label="Data")
ax[1].plot(X_plot, y_plot_bagging, color="crimson", label="Ensemble Prediction", linewidth=2)
ax[1].set_title(f"Bagging {estimator_choice} (N={n_estimators})")
ax[1].legend()

st.pyplot(fig)

# --- Logic Breakdown ---
st.markdown("---")
st.info("""
**What's happening here?**
* **Single Decision Tree:** Often creates a 'step-like' function that tries to pass through every noisy data point (Overfitting).
* **Bagging Regressor:** By averaging several trees, the 'steps' are averaged out, resulting in a much smoother curve that captures the underlying sine wave trend rather than the noise.
""")