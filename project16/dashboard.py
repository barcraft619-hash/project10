
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Прогноз продаж",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Прогнозирование продаж")
st.write("День 10 — анализ и прогноз выручки")

st.warning(
    "Внимание! Данные могут быть синтетическими. "
    "Прогноз является учебной оценкой и не гарантирует "
    "будущую выручку."
)

# Загрузка результатов прогнозирования
df = pd.read_csv("forecasts_test.csv", parse_dates=["date"])

# Расчёт MAE
mae_baseline = np.mean(
    abs(df["actual"] - df["baseline"])
)

mae_7 = np.mean(
    abs(df["actual"] - df["rolling_7"])
)

mae_14 = np.mean(
    abs(df["actual"] - df["rolling_14"])
)

# Показатели
col1, col2, col3 = st.columns(3)

col1.metric("MAE базовой модели", round(mae_baseline, 2))
col2.metric("MAE за 7 дней", round(mae_7, 2))
col3.metric("MAE за 14 дней", round(mae_14, 2))

# График
st.subheader("Факт и прогноз")

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(df["date"], df["actual"], label="Факт")
ax.plot(df["date"], df["baseline"], label="Базовая модель")
ax.plot(df["date"], df["rolling_7"], label="Среднее 7 дней")
ax.plot(df["date"], df["rolling_14"], label="Среднее 14 дней")

ax.set_xlabel("Дата")
ax.set_ylabel("Выручка")
ax.legend()
ax.grid()

st.pyplot(fig)

# Таблица
st.subheader("Таблица прогнозов")
st.dataframe(df, width="stretch")

# Лучшая модель
models = {
    "Базовая модель": mae_baseline,
    "Скользящая модель 7 дней": mae_7,
    "Скользящая модель 14 дней": mae_14
}

best = min(models, key=models.get)

st.success(f"Лучшая модель: {best}")

# Сравнение по дням недели
st.subheader("Продажи по дням недели")

df["weekday"] = df["date"].dt.day_name()

weekday_sales = (
    df.groupby("weekday")["actual"]
    .mean()
)

st.bar_chart(weekday_sales)

# Сравнение по месяцам
st.subheader("Продажи по месяцам")

df["month"] = df["date"].dt.to_period("M").astype(str)

monthly_sales = (
    df.groupby("month")["actual"]
    .mean()
)

st.bar_chart(monthly_sales)
