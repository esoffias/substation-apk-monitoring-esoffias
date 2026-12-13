from __future__ import annotations

import html
import sqlite3
import textwrap
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from sklearn.ensemble import IsolationForest


# =============================================================================
# ПОДСТАНЦИЯ АПК — ДЕМОНСТРАЦИОННАЯ ИИ-ПЛАТФОРМА МОНИТОРИНГА
# Запуск:
#   python -m pip install "streamlit>=1.40" pandas numpy plotly scikit-learn pillow
#   python -m streamlit run app.py
#
# Важно: приложение является учебной программной симуляцией. Оно не подключается
# к реальным датчикам, релейной защите, выключателям или исполнительным механизмам.
# Все измерения, аварии, события и записи оборудования в демонстрационной базе
# данных являются условными, пока пользователь не внесет собственные сведения.
# =============================================================================


# =============================================================================
# 1. ИКОНКА И НАСТРОЙКИ СТРАНИЦЫ
# =============================================================================


def create_favicon() -> Image.Image:
    """Создает favicon: буква S, переплетенная с неоновой молнией."""
    size = 128
    base = Image.new("RGBA", (size, size), (3, 5, 10, 255))
    draw = ImageDraw.Draw(base)
    draw.rounded_rectangle(
        (5, 5, size - 6, size - 6),
        radius=28,
        fill=(8, 15, 29, 255),
        outline=(0, 240, 255, 190),
        width=3,
    )

    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 91)
    except OSError:
        try:
            font = ImageFont.truetype("Arial.ttf", 91)
        except OSError:
            font = ImageFont.load_default()

    text = "S"
    bbox = draw.textbbox((0, 0), text, font=font, stroke_width=0)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    text_x = (size - text_width) / 2 - bbox[0] - 5
    text_y = (size - text_height) / 2 - bbox[1] - 8

    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)
    glow_draw.text((text_x, text_y), text, font=font, fill=(0, 240, 255, 230))
    bolt = [(83, 12), (59, 57), (77, 57), (43, 116), (55, 73), (39, 73)]
    glow_draw.line(bolt, fill=(0, 240, 255, 255), width=10, joint="curve")
    blurred = glow.filter(ImageFilter.GaussianBlur(9))
    base = Image.alpha_composite(base, blurred)

    foreground = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    foreground_draw = ImageDraw.Draw(foreground)
    foreground_draw.text(
        (text_x, text_y),
        text,
        font=font,
        fill=(226, 252, 255, 255),
        stroke_width=1,
        stroke_fill=(0, 240, 255, 255),
    )
    foreground_draw.line(bolt, fill=(0, 240, 255, 255), width=6, joint="curve")
    foreground_draw.line(bolt, fill=(225, 255, 255, 255), width=2, joint="curve")
    return Image.alpha_composite(base, foreground)


st.set_page_config(
    page_title="Подстанция АПК | Интеллектуальный мониторинг",
    page_icon=create_favicon(),
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={
        "About": "Демонстрационная платформа мониторинга электрических подстанций агропромышленного комплекса.",
    },
)
