import os
import threading
import numpy as np
import pandas as pd
import yfinance as yf
from flask import Flask, render_template
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

FEATURES = ["Media_Movil_7d", "Media_Movil_25d", "Volatilidad", "Volume"]


def entrenar(datos):
    modelo = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=4)
    modelo.fit(datos[FEATURES], datos["Target"].astype(int))
    return modelo


def evaluar(ultimo_dia, filas, dias=30):
    """Simula los últimos días: cada predicción usa solo datos anteriores."""
    historial = []
    datos = pd.DataFrame(list(filas), columns=["fecha", *FEATURES, "Target"])
    for i in range(len(datos) - dias, len(datos)):
        fila = datos.iloc[[i]]
        pred = int(entrenar(datos.iloc[:i]).predict(fila[FEATURES])[0])
        real = int(fila["Target"].iloc[0])
        historial.append((fila["fecha"].iloc[0], pred, real))
    aciertos = sum(p == r for _, p, r in historial)
    subidas = sum(r for _, _, r in historial)
    fecha, pred, real = historial[-1]
    return {
        "dias": dias,
        "aciertos": aciertos,
        "porcentaje": round(aciertos * 100 / dias),
        "referencia": round(max(subidas, dias - subidas) * 100 / dias),
        "ayer_fecha": fecha,
        "ayer_pred": "SUBE" if pred else "BAJA",
        "ayer_real": "SUBE" if real else "BAJA",
        "ayer_ok": pred == real,
    }

resultados = {}
en_curso = set()
candado = threading.Lock()


def calcular(clave, filas):
    try:
        resultados[clave] = evaluar(clave, filas)
    except Exception:
        app.logger.exception("No se pudo calcular el historial")
    finally:
        en_curso.discard(clave)


def historial_en_segundo_plano(clave, filas):
    """Devuelve el historial si ya está listo; si no, lo calcula aparte."""
    with candado:
        if clave not in resultados and clave not in en_curso:
            en_curso.add(clave)
            threading.Thread(target=calcular, args=(clave, filas), daemon=True).start()
    return resultados.get(clave)


@app.route('/')
@app.route('/predecir')
def predecir():
    try:
        df = yf.download("BTC-USD", period="2y", interval="1d", progress=False)
        if df.empty:
            return render_template(
                "index.html",
                error="Yahoo Finance no devolvió datos. Inténtalo de nuevo más tarde.",
            ), 503

        if isinstance(df.columns, pd.MultiIndex):
            for level in range(df.columns.nlevels):
                columns = df.columns.get_level_values(level)
                if {"Close", "Volume"}.issubset(columns):
                    df.columns = columns
                    break

        if not {"Close", "Volume"}.issubset(df.columns):
            raise ValueError("La descarga no contiene las columnas Close y Volume.")

        # Se descarta la vela de hoy (UTC) porque aún no ha cerrado
        hoy = pd.Timestamp.now(tz="UTC").date()
        df = df[df.index.date < hoy].copy()

        df["Media_Movil_7d"] = df["Close"].rolling(window=7).mean()
        df["Media_Movil_25d"] = df["Close"].rolling(window=25).mean()
        df["Retorno"] = df["Close"].pct_change()
        df["Volatilidad"] = df["Retorno"].rolling(window=7).std()
        siguiente = df["Close"].shift(-1)
        # El último día no tiene resultado todavía: queda como NaN
        df["Target"] = (siguiente > df["Close"]).astype(float).where(siguiente.notna())
        df.dropna(subset=FEATURES, inplace=True)
        conocidos = df.dropna(subset=["Target"])

        X = df[FEATURES]
        modelo = entrenar(conocidos)

        filas = tuple(
            (i.strftime("%Y-%m-%d"), *r)
            for i, r in zip(conocidos.index, conocidos[FEATURES + ["Target"]].itertuples(index=False))
        )
        evaluacion = historial_en_segundo_plano(filas[-1][0], filas)

        ultima_fila = X.tail(1)
        prediccion_manana = int(modelo.predict(ultima_fila)[0])
        prob_subir = float(modelo.predict_proba(ultima_fila)[:, 1][0])

        precio_actual = float(df["Close"].iloc[-1])
        fecha_actual = df.index[-1].strftime('%Y-%m-%d')
        direccion = "SUBE" if prediccion_manana == 1 else "BAJA"

        if prediccion_manana == 1 and prob_subir >= 0.55:
            recomendacion = "COMPRAR"
            motivo = f"El modelo detecta una tendencia alcista sólida con un {prob_subir*100:.2f}% de probabilidad de incremento para mañana."
        elif prediccion_manana == 0 and prob_subir <= 0.45:
            recomendacion = "VENDER"
            motivo = f"El modelo proyecta una posible corrección o baja ({100 - prob_subir*100:.2f}% de probabilidad de caída)."
        else:
            recomendacion = "MANTENER / ESPERAR"
            motivo = f"El mercado muestra indecisión. La probabilidad de subida está muy cerca del 50% ({prob_subir*100:.2f}%). Es mejor no arriesgar."

        contexto_datos = {
            "cripto": "BTC-USD",
            "fecha": fecha_actual,
            "precio": f"{precio_actual:,.2f}",
            "prediccion": direccion,
            "prob_subir": f"{prob_subir * 100:.2f}",
            "recomendacion": recomendacion,
            "motivo": motivo,
            "nota": "Modelo educativo basado en Machine Learning (Random Forest). No constituye asesoría financiera real."
        }

        return render_template("index.html", data=contexto_datos, ev=evaluacion)

    except Exception:
        app.logger.exception("No se pudo generar la predicción de Bitcoin")
        return render_template(
            "index.html",
            error="No se pudo generar la predicción. Inténtalo de nuevo más tarde.",
        ), 503

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)