"""
Paquete de modelos comparables de riesgo financiero SBS (Capa 4):
- linear.py : Regresión Logística Multinomial y Ordinal (Frank & Hall)
- rf.py     : Random Forest regularizado y balanceado
- gbdt.py   : LightGBM y XGBoost con pesos por clase y early stopping interno temporal
- nn.py     : Redes Neuronales (MLP tabular y LSTM secuencial con fusión estática)
- train_all.py : Orquestador de entrenamiento, ablación y persistencia de artefactos OOF/finales
"""
