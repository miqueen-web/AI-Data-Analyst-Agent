"""
visualization.py
Interactive Plotly visualization engine, automatic chart recommendations,
dark-navy/purple theme styling, and static PNG rendering for PDF reports.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns

from data_analyzer import detect_column_types

SUPPORTED_CHART_TYPES = [
    "bar",
    "line",
    "scatter",
    "histogram",
    "pie",
    "box",
    "heatmap",
]

CHART_LABELS = {
    "bar": "Bar Chart",
    "line": "Line Chart",
    "scatter": "Scatter Plot",
    "histogram": "Histogram",
    "pie": "Pie Chart",
    "box": "Box Plot",
    "heatmap": "Correlation Heatmap",
}

PURPLE_PALETTE = [
    "#6366F1",
    "#06B6D4",
    "#8B5CF6",
    "#10B981",
    "#F59E0B",
    "#EC4899",
    "#3B82F6",
    "#14B8A6",
]


def apply_plotly_theme(fig: go.Figure, title: str = "") -> go.Figure:
    """Apply consistent executive dark-slate and indigo styling to a Plotly figure."""
    layout_kwargs: Dict[str, Any] = dict(
        template="plotly_dark",
        paper_bgcolor="rgba(14, 22, 41, 0.72)",
        plot_bgcolor="rgba(10, 16, 32, 0.65)",
        font=dict(color="#E2E8F0", family="Inter, Plus Jakarta Sans, Segoe UI, sans-serif", size=12),
        colorway=PURPLE_PALETTE,
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="rgba(99, 102, 241, 0.65)",
            font=dict(color="#F8FAFC", size=12, family="Inter, Segoe UI, sans-serif"),
        ),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.78)",
            bordercolor="rgba(148, 163, 184, 0.18)",
            borderwidth=1,
            font=dict(size=11, color="#CBD5E1"),
        ),
        margin=dict(l=48, r=28, t=58, b=46),
    )
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=16, color="#F8FAFC", family="Plus Jakarta Sans, Inter, Segoe UI, sans-serif"),
            x=0.02,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.10)",
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        linecolor="rgba(148, 163, 184, 0.18)",
        tickfont=dict(color="#94A3B8", size=11),
        title_font=dict(color="#CBD5E1", size=12),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(148, 163, 184, 0.10)",
        zerolinecolor="rgba(148, 163, 184, 0.22)",
        linecolor="rgba(148, 163, 184, 0.18)",
        tickfont=dict(color="#94A3B8", size=11),
        title_font=dict(color="#CBD5E1", size=12),
    )
    return fig


def _apply_dark_theme(fig: go.Figure, title: str) -> go.Figure:
    """Apply consistent dark slate and indigo styling to a Plotly figure."""
    return apply_plotly_theme(fig, title=title)


def recommend_charts(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Recommend relevant charts based on the dataset's detected column types."""
    if df is None or df.empty:
        return []

    col_types = detect_column_types(df)
    num_cols = [c for c in col_types["numerical"] if c not in col_types["identifier"]]
    cat_cols = [c for c in col_types["categorical"] if c not in col_types["identifier"]]
    dt_cols = col_types["datetime"]

    # Prefer low-to-medium cardinality categoricals for readable charts
    readable_cats = [c for c in cat_cols if 2 <= df[c].nunique(dropna=True) <= 20]
    if not readable_cats and cat_cols:
        readable_cats = cat_cols

    recommendations: List[Dict[str, Any]] = []

    if dt_cols and num_cols:
        recommendations.append(
            {
                "chart_type": "line",
                "x": dt_cols[0],
                "y": num_cols[0],
                "title": f"{num_cols[0]} Trend Over {dt_cols[0]}",
                "reason": "Time-series / ordered trend across a datetime column.",
            }
        )

    if readable_cats and num_cols:
        recommendations.append(
            {
                "chart_type": "bar",
                "x": readable_cats[0],
                "y": num_cols[0],
                "agg_func": "sum",
                "title": f"Total {num_cols[0]} by {readable_cats[0]}",
                "reason": "Compare numerical totals across top categories.",
            }
        )
        recommendations.append(
            {
                "chart_type": "box",
                "x": readable_cats[0],
                "y": num_cols[0],
                "title": f"{num_cols[0]} Distribution & Outliers by {readable_cats[0]}",
                "reason": "Inspect spread, median, and outliers across groups.",
            }
        )

    if num_cols:
        recommendations.append(
            {
                "chart_type": "histogram",
                "x": num_cols[0],
                "title": f"Distribution of {num_cols[0]}",
                "reason": "Inspect skewness and frequency distribution of a key numeric metric.",
            }
        )

    if len(num_cols) >= 2:
        recommendations.append(
            {
                "chart_type": "scatter",
                "x": num_cols[0],
                "y": num_cols[1],
                "color": readable_cats[0] if readable_cats else None,
                "title": f"{num_cols[1]} vs {num_cols[0]}",
                "reason": "Explore relationship and clusters between two numerical variables.",
            }
        )
        recommendations.append(
            {
                "chart_type": "heatmap",
                "title": "Numerical Feature Correlation Heatmap",
                "reason": "Identify positive and negative linear correlations across numeric columns.",
            }
        )

    if readable_cats:
        recommendations.append(
            {
                "chart_type": "pie",
                "x": readable_cats[0],
                "y": num_cols[0] if num_cols else None,
                "agg_func": "sum" if num_cols else "count",
                "title": f"Share of {num_cols[0] if num_cols else 'Records'} by {readable_cats[0]}",
                "reason": "Proportional breakdown of top categories.",
            }
        )

    return recommendations[:6]


def create_plotly_chart(
    df: pd.DataFrame,
    chart_type: str,
    x: Optional[str] = None,
    y: Optional[str] = None,
    color: Optional[str] = None,
    agg_func: str = "mean",
    title: Optional[str] = None,
    top_n: int = 15,
) -> Tuple[Optional[go.Figure], Optional[str]]:
    """
    Build a validated interactive Plotly figure.

    Returns (fig, error_message). If error_message is not None, fig is None.
    """
    if df is None or df.empty:
        return None, "Cannot generate chart: dataset is empty."

    ctype = (chart_type or "").strip().lower()
    if ctype not in SUPPORTED_CHART_TYPES:
        return None, f"Unsupported chart type '{chart_type}'. Supported: {', '.join(SUPPORTED_CHART_TYPES)}."

    col_types = detect_column_types(df)
    num_cols = col_types["numerical"]

    for col_arg, label in ((x, "X-axis"), (y, "Y-axis"), (color, "Color")):
        if col_arg and col_arg not in df.columns:
            return None, f"{label} column '{col_arg}' not found in dataset."

    try:
        if ctype == "heatmap":
            if len(num_cols) < 2:
                return None, "Correlation heatmap requires at least two numerical columns."
            corr = df[num_cols].corr().round(3)
            fig = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                aspect="auto",
            )
            chart_title = title or "Correlation Heatmap (Pearson)"
            return _apply_dark_theme(fig, chart_title), None

        if ctype == "histogram":
            target_x = x or (num_cols[0] if num_cols else df.columns[0])
            fig = px.histogram(
                df,
                x=target_x,
                color=color,
                nbins=30,
                marginal="box" if target_x in num_cols else None,
                color_discrete_sequence=PURPLE_PALETTE,
            )
            chart_title = title or f"Distribution of {target_x}"
            return _apply_dark_theme(fig, chart_title), None

        if ctype == "box":
            if not y and not x:
                if not num_cols:
                    return None, "Box plot requires at least one numerical column."
                y = num_cols[0]
            target_y = y or x
            if target_y not in num_cols:
                return None, f"Box plot Y-axis '{target_y}' must be numerical."
            target_x = x if (x and x != target_y) else None
            plot_df = df.copy()
            if target_x and plot_df[target_x].nunique(dropna=True) > top_n:
                top_cats = plot_df[target_x].value_counts().head(top_n).index
                plot_df = plot_df[plot_df[target_x].isin(top_cats)]
            fig = px.box(
                plot_df,
                x=target_x,
                y=target_y,
                color=color or target_x,
                color_discrete_sequence=PURPLE_PALETTE,
            )
            chart_title = title or (
                f"{target_y} Box Plot by {target_x}" if target_x else f"Box Plot of {target_y}"
            )
            return _apply_dark_theme(fig, chart_title), None

        if ctype == "bar":
            if not x:
                return None, "Bar chart requires an X-axis column."
            if y and y in num_cols:
                valid_agg = agg_func if agg_func in {"sum", "mean", "median", "count", "max", "min"} else "sum"
                grouped = (
                    df.groupby(x, dropna=False)[y]
                    .agg(valid_agg)
                    .sort_values(ascending=False)
                    .head(top_n)
                    .reset_index()
                )
                fig = px.bar(
                    grouped,
                    x=x,
                    y=y,
                    color=x,
                    color_discrete_sequence=PURPLE_PALETTE,
                    text_auto=".3s",
                )
                fig.update_traces(marker_line_width=0, textposition="outside", cliponaxis=False)
                chart_title = title or f"{valid_agg.title()} of {y} by {x} (Top {len(grouped)})"
            else:
                counts = df[x].value_counts(dropna=False).head(top_n).reset_index()
                counts.columns = [x, "count"]
                fig = px.bar(
                    counts,
                    x=x,
                    y="count",
                    color=x,
                    color_discrete_sequence=PURPLE_PALETTE,
                    text_auto=True,
                )
                fig.update_traces(marker_line_width=0, textposition="outside", cliponaxis=False)
                chart_title = title or f"Record Count by {x} (Top {len(counts)})"
            return _apply_dark_theme(fig, chart_title), None

        if ctype == "pie":
            if not x:
                return None, "Pie chart requires a category column (X-axis)."
            if y and y in num_cols:
                valid_agg = agg_func if agg_func in {"sum", "mean", "count"} else "sum"
                grouped = (
                    df.groupby(x, dropna=False)[y]
                    .agg(valid_agg)
                    .sort_values(ascending=False)
                    .head(min(top_n, 12))
                    .reset_index()
                )
                grouped[y] = grouped[y].clip(lower=0)
                fig = px.pie(
                    grouped,
                    names=x,
                    values=y,
                    hole=0.48,
                    color_discrete_sequence=PURPLE_PALETTE,
                )
                fig.update_traces(
                    textposition="inside",
                    textinfo="percent+label",
                    marker=dict(line=dict(color="#070B14", width=2)),
                )
                chart_title = title or f"{valid_agg.title()} of {y} Share by {x}"
            else:
                counts = df[x].value_counts(dropna=False).head(min(top_n, 12)).reset_index()
                counts.columns = [x, "count"]
                fig = px.pie(
                    counts,
                    names=x,
                    values="count",
                    hole=0.48,
                    color_discrete_sequence=PURPLE_PALETTE,
                )
                fig.update_traces(
                    textposition="inside",
                    textinfo="percent+label",
                    marker=dict(line=dict(color="#070B14", width=2)),
                )
                chart_title = title or f"Proportion by {x}"
            return _apply_dark_theme(fig, chart_title), None

        if ctype == "line":
            if not x or not y:
                return None, "Line chart requires both X-axis and Y-axis columns."
            if y not in num_cols:
                return None, f"Line chart Y-axis '{y}' must be numerical."
            plot_df = df.copy()
            if x in col_types["datetime"] and not pd.api.types.is_datetime64_any_dtype(plot_df[x]):
                plot_df[x] = pd.to_datetime(plot_df[x], errors="coerce")
            plot_df = plot_df.dropna(subset=[x, y])
            if color and color in plot_df.columns:
                grouped = (
                    plot_df.groupby([x, color], dropna=False)[y]
                    .agg(agg_func if agg_func in {"sum", "mean", "median"} else "mean")
                    .reset_index()
                    .sort_values(by=x)
                )
                fig = px.line(
                    grouped,
                    x=x,
                    y=y,
                    color=color,
                    markers=len(grouped) <= 60,
                    color_discrete_sequence=PURPLE_PALETTE,
                )
            else:
                grouped = (
                    plot_df.groupby(x, dropna=False)[y]
                    .agg(agg_func if agg_func in {"sum", "mean", "median"} else "mean")
                    .reset_index()
                    .sort_values(by=x)
                )
                fig = px.line(
                    grouped,
                    x=x,
                    y=y,
                    markers=len(grouped) <= 60,
                    color_discrete_sequence=PURPLE_PALETTE,
                )
            fig.update_traces(line=dict(width=2.5), marker=dict(size=6))
            fig.update_layout(hovermode="x unified")
            chart_title = title or f"{y} Over {x}"
            return _apply_dark_theme(fig, chart_title), None

        if ctype == "scatter":
            if not x or not y:
                return None, "Scatter plot requires both X-axis and Y-axis columns."
            if x not in num_cols or y not in num_cols:
                return None, "Scatter plot requires numerical columns for both X and Y axes."
            sample_df = df.sample(n=min(len(df), 3000), random_state=42) if len(df) > 3000 else df
            fig = px.scatter(
                sample_df,
                x=x,
                y=y,
                color=color,
                opacity=0.82,
                color_discrete_sequence=PURPLE_PALETTE,
            )
            chart_title = title or f"{y} vs {x}"
            return _apply_dark_theme(fig, chart_title), None

    except Exception as exc:
        return None, f"Failed to build {ctype} chart: {exc}"

    return None, "Could not construct chart with the given parameters."


def export_plotly_png_bytes(fig: go.Figure) -> Optional[bytes]:
    """Export a Plotly figure to PNG bytes if kaleido is available; returns None otherwise."""
    try:
        return fig.to_image(format="png", width=1100, height=620, scale=2)
    except Exception:
        return None


def generate_matplotlib_report_charts(df: pd.DataFrame) -> List[Tuple[str, bytes]]:
    """
    Generate crisp Matplotlib/Seaborn PNG charts in memory for PDF reports.
    Works reliably without external headless browser binaries.
    """
    charts: List[Tuple[str, bytes]] = []
    if df is None or df.empty:
        return charts

    col_types = detect_column_types(df)
    num_cols = [c for c in col_types["numerical"] if c not in col_types["identifier"]]
    cat_cols = [c for c in col_types["categorical"] if c not in col_types["identifier"]]

    sns.set_theme(style="whitegrid")

    # 1. Correlation Heatmap (if >= 2 numerical columns)
    if len(num_cols) >= 2:
        fig, ax = plt.subplots(figsize=(7.5, 5.0), dpi=150)
        corr = df[num_cols[:10]].corr()
        sns.heatmap(
            corr,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            linewidths=0.5,
            ax=ax,
        )
        ax.set_title("Correlation Heatmap of Numerical Features", fontsize=12, fontweight="bold", pad=12)
        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        charts.append(("Correlation Heatmap of Numerical Features", buf.getvalue()))

    # 2. Distribution of primary numerical feature
    if num_cols:
        col = num_cols[0]
        fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
        sns.histplot(df[col].dropna(), kde=True, color="#6D28D9", ax=ax)
        ax.set_title(f"Distribution of {col}", fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        charts.append((f"Distribution of {col}", buf.getvalue()))

    # 3. Category Breakdown Bar Chart
    if cat_cols:
        cat_col = cat_cols[0]
        fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
        if num_cols:
            num_col = num_cols[0]
            top_data = (
                df.groupby(cat_col, dropna=False)[num_col]
                .sum()
                .sort_values(ascending=False)
                .head(10)
            )
            sns.barplot(x=top_data.values, y=top_data.index.astype(str), color="#7C3AED", ax=ax)
            ax.set_title(f"Top {len(top_data)} {cat_col} by Total {num_col}", fontsize=12, fontweight="bold")
            ax.set_xlabel(f"Total {num_col}")
            ax.set_ylabel(cat_col)
        else:
            top_data = df[cat_col].astype(str).value_counts().head(10)
            sns.barplot(x=top_data.values, y=top_data.index, color="#7C3AED", ax=ax)
            ax.set_title(f"Top {len(top_data)} Categories in {cat_col}", fontsize=12, fontweight="bold")
            ax.set_xlabel("Count")
            ax.set_ylabel(cat_col)
        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150)
        plt.close(fig)
        charts.append((ax.get_title(), buf.getvalue()))

    return charts

