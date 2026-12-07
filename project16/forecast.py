
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Загрузка данных
s = pd.read_csv(
    'data/clean/sales.csv',
    parse_dates=['date']
)

# Оставляем только оплаченные продажи
s = s.loc[s.status.eq('paid')].copy()
s['revenue'] = s['price'] * s['quantity']

# Агрегация по дням
daily = (
    s.groupby(s.date.dt.normalize()).revenue.sum()
    .asfreq('D', fill_value=0)
)

# Разделение по времени
train = daily.iloc[:-30]
test = daily.iloc[-30:]

# Модель 1: значение 7 дней назад
baseline = daily.shift(7).reindex(test.index)

# Модель 2: среднее за предыдущие 7 дней
rolling7 = (
    daily.shift(1)
    .rolling(7)
    .mean()
    .reindex(test.index)
)

# Модель 3: среднее за предыдущие 14 дней
rolling14 = (
    daily.shift(1)
    .rolling(14)
    .mean()
    .reindex(test.index)
)

# Проверка прогнозов
assert len(test) == 30
assert not baseline.isna().any()
assert not rolling7.isna().any()
assert not rolling14.isna().any()

# Расчёт MAE
mae = {
    'Базовая модель': np.mean(abs(test - baseline)),
    'Скользящая 7 дней': np.mean(abs(test - rolling7)),
    'Скользящая 14 дней': np.mean(abs(test - rolling14))
}

for name, value in mae.items():
    print(name, round(value, 2))

# Выбор лучшей модели
best_model = min(mae, key=mae.get)
print('Лучшая модель:', best_model)

# Сохранение таблицы
result = pd.DataFrame({
    'date': test.index,
    'actual': test.values,
    'baseline': baseline.values,
    'rolling_7': rolling7.values,
    'rolling_14': rolling14.values
})

for column in ['baseline', 'rolling_7', 'rolling_14']:
    result[f'error_{column}'] = (
        result['actual'] - result[column]
    ).abs()

result.to_csv(
    'forecasts_test.csv',
    index=False
)

# График
plt.figure(figsize=(13, 6))
plt.plot(test.index, test.values, label='Факт')
plt.plot(test.index, baseline.values, label='Базовая модель')
plt.plot(test.index, rolling7.values, label='Среднее 7 дней')
plt.plot(test.index, rolling14.values, label='Среднее 14 дней')

plt.title('Фактические и прогнозируемые продажи')
plt.xlabel('Дата')
plt.ylabel('Выручка')
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig('forecast_plot.png')
plt.close()
print("График сохранён в forecast_plot.png")

# Прогноз следующего дня
next_day = {
    'baseline': daily.iloc[-7],
    'rolling_7': daily.iloc[-7:].mean(),
    'rolling_14': daily.iloc[-14:].mean()
}

selected = {
    'Базовая модель': 'baseline',
    'Скользящая 7 дней': 'rolling_7',
    'Скользящая 14 дней': 'rolling_14'
}[best_model]

print('Прогноз на следующий день:', next_day[selected])


# Анализ по дням недели
weekday_analysis = daily.groupby(daily.index.day_name()).mean()

print("\nСредняя выручка по дням недели:")
print(weekday_analysis.round(2))

# Анализ по месяцам
monthly_analysis = daily.groupby(daily.index.to_period("M")).mean()

print("\nСредняя выручка по месяцам:")
print(monthly_analysis.round(2))

# Сохранение анализа
weekday_analysis.to_csv("weekday_analysis.csv")
monthly_analysis.to_csv("monthly_analysis.csv")

print("\nАнализ сохранён!")
