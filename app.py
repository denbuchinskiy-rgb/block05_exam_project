"""
Streamlit-интерфейс для проекта DataAnalyzer (блок 6).

Запуск:
    streamlit run app.py
"""

from __future__ import annotations

import io
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    CATEGORICAL_FEATURES,
    CHARTS_DIR,
    NUMERIC_FEATURES,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_COLUMNS,
    RAW_DATA_PATH,
    REPORTS_DIR,
    SHEET_NAME,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_loader import load_sales_data, validate_columns
from src.evaluation import calculate_regression_metrics
from src.features import prepare_sales_features
from src.modeling import build_regression_pipeline, split_data
from src.reporting import save_markdown_report
from src.visualization import (
    build_predictions_dataframe,
    save_error_histogram,
    save_fact_prediction_plot,
)

# ============================================================
# Конфигурация страницы
# ============================================================
st.set_page_config(
    page_title="DataAnalyzer — анализ продаж",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Кэш и служебные функции
# ============================================================
@st.cache_data(show_spinner=False)
def load_data_from_path(path: str) -> pd.DataFrame:
    return load_sales_data(Path(path), sheet_name=SHEET_NAME)


@st.cache_data(show_spinner=False)
def load_data_from_upload(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(file_bytes), sheet_name=SHEET_NAME)


@st.cache_data(show_spinner=False)
def prepare_features(df: pd.DataFrame):
    X, y, prepared = prepare_sales_features(df, target_column=TARGET_COLUMN)
    return X, y, prepared


def init_state():
    defaults = {
        "metrics": None,
        "predictions_df": None,
        "model": None,
        "X_train": None,
        "X_test": None,
        "y_train": None,
        "y_test": None,
        "train_params": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


init_state()


# ============================================================
# Боковая панель — настройки
# ============================================================
with st.sidebar:
    st.title("⚙️ Настройки")

    st.subheader("Источник данных")
    source = st.radio(
        "Откуда брать данные:",
        ["По умолчанию", "Загрузить файл"],
        index=0,
    )
    uploaded = None
    if source == "Загрузить файл":
        uploaded = st.file_uploader("Excel-файл (.xlsx / .xls)", type=["xlsx", "xls"])

    st.divider()
    st.subheader("Модель")
    model_type = st.selectbox(
        "Тип модели",
        ["linear", "ridge", "lasso"],
        index=0,
        help="Доступные типы определяются в src/modeling.py",
    )
    test_size = st.slider("Доля теста", 0.1, 0.5, float(TEST_SIZE), 0.05)
    random_state = st.number_input("random_state", 0, 9999, int(RANDOM_STATE))

    st.divider()
    train_clicked = st.button(
        "🚀 Обучить модель", type="primary", use_container_width=True
    )

    st.divider()
    st.caption(f"🎯 Целевая переменная: `{TARGET_COLUMN}`")
    st.caption(f"🔢 Числовые: {', '.join(NUMERIC_FEATURES)}")
    st.caption(f"🔤 Категориальные: {', '.join(CATEGORICAL_FEATURES)}")


# ============================================================
# Заголовок
# ============================================================
st.title("📊 DataAnalyzer")
st.caption("Анализ продаж и прогнозирование целевого показателя")

# ============================================================
# Загрузка данных
# ============================================================
try:
    if source == "Загрузить файл":
        if uploaded is None:
            st.info("📥 Загрузите Excel-файл в боковой панели слева.")
            st.stop()
        df_raw = load_data_from_upload(uploaded.getvalue())
    else:
        df_raw = load_data_from_path(str(RAW_DATA_PATH))
except Exception as exc:  # noqa: BLE001
    st.error(f"Не удалось загрузить данные: {exc}")
    st.stop()

try:
    validate_columns(df_raw, RAW_COLUMNS)
except Exception as exc:  # noqa: BLE001
    st.error(f"Ошибка валидации колонок: {exc}")
    st.stop()

# ============================================================
# Подготовка признаков
# ============================================================
try:
    X, y, prepared_data = prepare_features(df_raw)
except Exception as exc:  # noqa: BLE001
    st.error(f"Ошибка при подготовке признаков: {exc}")
    st.stop()

# ============================================================
# Вкладки
# ============================================================
tab_data, tab_features, tab_train, tab_results, tab_report = st.tabs(
    ["📋 Данные", "⚙️ Признаки", "🎯 Обучение", "📈 Результаты", "📄 Отчёт"]
)

# ------------------ 1. Данные ------------------
with tab_data:
    st.subheader("Исходные данные")
    c1, c2, c3 = st.columns(3)
    c1.metric("Строк", f"{len(df_raw):,}".replace(",", " "))
    c2.metric("Колонок", len(df_raw.columns))
    c3.metric("Пропусков", int(df_raw.isna().sum().sum()))

    st.dataframe(df_raw.head(200), use_container_width=True, height=380)

    with st.expander("📊 Описательная статистика"):
        st.dataframe(
            df_raw.describe(include="all").T,
            use_container_width=True,
            height=380,
        )

# ------------------ 2. Признаки ------------------
with tab_features:
    st.subheader("Подготовленные признаки")
    c1, c2, c3 = st.columns(3)
    c1.metric("X", f"{X.shape[0]} × {X.shape[1]}")
    c2.metric("y", str(y.shape[0]))
    c3.metric("Колонок в X", str(X.shape[1]))

    st.dataframe(prepared_data.head(200), use_container_width=True, height=380)

    st.download_button(
        "💾 Скачать prepared_sales_data.csv",
        data=prepared_data.to_csv(index=False).encode("utf-8"),
        file_name="prepared_sales_data.csv",
        mime="text/csv",
    )

# ------------------ 3. Обучение ------------------
with tab_train:
    st.subheader("Параметры обучения")
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"**Модель:** `{model_type}`")
    c2.markdown(f"**test_size:** `{test_size}`")
    c3.markdown(f"**random_state:** `{random_state}`")

    if train_clicked:
        with st.spinner("Обучение модели..."):
            try:
                X_train, X_test, y_train, y_test = split_data(
                    X, y, test_size=test_size, random_state=int(random_state)
                )
                model = build_regression_pipeline(
                    numeric_features=NUMERIC_FEATURES,
                    categorical_features=CATEGORICAL_FEATURES,
                    model_type=model_type,
                    random_state=int(random_state),
                )
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)
                metrics = calculate_regression_metrics(y_test, predictions)
                predictions_df = build_predictions_dataframe(
                    y_true=y_test.reset_index(drop=True),
                    y_pred=predictions,
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Ошибка обучения: {exc}")
            else:
                st.session_state.update(
                    metrics=metrics,
                    predictions_df=predictions_df,
                    model=model,
                    X_train=X_train,
                    X_test=X_test,
                    y_train=y_train,
                    y_test=y_test,
                    train_params={
                        "model_type": model_type,
                        "test_size": test_size,
                        "random_state": random_state,
                    },
                )
                st.success("✅ Модель обучена. Переходите на вкладку «Результаты».")

    if st.session_state.model is None:
        st.info("Нажмите **🚀 Обучить модель** в боковой панели, чтобы начать.")
    else:
        p = st.session_state.train_params
        st.caption(
            f"Последнее обучение: модель=`{p['model_type']}`, "
            f"test_size=`{p['test_size']}`, random_state=`{p['random_state']}`"
        )

# ------------------ 4. Результаты ------------------
with tab_results:
    if st.session_state.metrics is None:
        st.info("Обучите модель на вкладке «Обучение».")
    else:
        metrics = st.session_state.metrics
        st.subheader("Метрики качества")

        cols = st.columns(len(metrics))
        for col, (name, value) in zip(cols, metrics.items()):
            col.metric(name.upper(), f"{value:,.4f}")

        preds = st.session_state.predictions_df

        # График «Факт vs Прогноз»
        st.subheader("Факт vs Прогноз")
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=preds["y_true"],
                y=preds["y_pred"],
                mode="markers",
                name="Прогнозы",
                marker=dict(size=6, opacity=0.6),
            )
        )
        lo = float(min(preds["y_true"].min(), preds["y_pred"].min()))
        hi = float(max(preds["y_true"].max(), preds["y_pred"].max()))
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                name="Идеал",
                line=dict(color="red", dash="dash"),
            )
        )
        fig.update_layout(
            xaxis_title="Факт",
            yaxis_title="Прогноз",
            height=450,
            margin=dict(l=10, r=10, t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Гистограмма ошибок
        st.subheader("Распределение ошибок")
        fig2 = px.histogram(
            preds, x="error", nbins=30, labels={"error": "Ошибка (y_true − y_pred)"}
        )
        fig2.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig2, use_container_width=True)

        # Скачивание
        c1, c2 = st.columns(2)
        c1.download_button(
            "💾 Скачать predictions.csv",
            data=preds.to_csv(index=False).encode("utf-8"),
            file_name="predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if st.session_state.model is not None:
            buf = io.BytesIO()
            joblib.dump(st.session_state.model, buf)
            c2.download_button(
                "📦 Скачать модель (.joblib)",
                data=buf.getvalue(),
                file_name="model.joblib",
                mime="application/octet-stream",
                use_container_width=True,
            )

# ------------------ 5. Отчёт ------------------
with tab_report:
    st.subheader("Итоговый markdown-отчёт")

    if st.button("📝 Сформировать отчёт и сохранить графики", type="primary"):
        if st.session_state.metrics is None:
            st.warning("Сначала обучите модель.")
        else:
            with st.spinner("Формируем отчёты..."):
                REPORTS_DIR.mkdir(parents=True, exist_ok=True)
                CHARTS_DIR.mkdir(parents=True, exist_ok=True)
                PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

                preds = st.session_state.predictions_df
                p = st.session_state.train_params

                save_fact_prediction_plot(
                    y_true=preds["y_true"],
                    y_pred=preds["y_pred"],
                    output_path=CHARTS_DIR / "fact_vs_prediction.png",
                )
                save_error_histogram(
                    errors=preds["error"],
                    output_path=CHARTS_DIR / "error_histogram.png",
                )
                save_markdown_report(
                    output_path=REPORTS_DIR / "final_report.md",
                    metrics=st.session_state.metrics,
                    model_name=f"{p['model_type']} with preprocessing Pipeline",
                    target_column=TARGET_COLUMN,
                    numeric_features=NUMERIC_FEATURES,
                    categorical_features=CATEGORICAL_FEATURES,
                )
            st.success("✅ Отчёт и графики сохранены.")

    report_path = REPORTS_DIR / "final_report.md"
    if report_path.exists():
        st.markdown(report_path.read_text(encoding="utf-8"))
        st.download_button(
            "💾 Скачать final_report.md",
            data=report_path.read_bytes(),
            file_name="final_report.md",
            mime="text/markdown",
        )
        for img in ("fact_vs_prediction.png", "error_histogram.png"):
            img_path = CHARTS_DIR / img
            if img_path.exists():
                st.image(str(img_path), caption=img)
    else:
        st.info("Отчёт ещё не сформирован.")