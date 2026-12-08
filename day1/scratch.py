import streamlit as st
from sklearn.linear_model import SGDClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import load_digits

X, y = load_digits(return_X_y=True)
model = MLPClassifier(max_iter=500).fit(X[:1500], y[:1500])

st.metric("Accuracy", f"{model.score(X[1500:], y[1500:]):.2%}")
i = st.slider("Pick test image", 1500, 1796)
st.image(X[i].reshape(8, 8) / 16, width=150, clamp=True)
st.success(f"AI says: {model.predict([X[i]])[0]} | Real: {y[i]}")