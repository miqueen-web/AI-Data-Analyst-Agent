"""
report_generator.py
Automated executive PDF report generation using ReportLab,
combining dataset diagnostics, statistics, insights, charts, and ML results.
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from agent import compute_deterministic_insights
from data_analyzer import (
    detect_outliers_iqr,
    get_dataset_profile,
    get_descriptive_statistics,
)
from visualization import generate_matplotlib_report_charts

REPORTS_DIR = Path(__file__).resolve().parent / "reports"

NAVY_HEADER = colors.HexColor("#0F172A")
PURPLE_ACCENT = colors.HexColor("#6D28D9")
LIGHT_BG = colors.HexColor("#F8FAFC")
BORDER_GRAY = colors.HexColor("#CBD5E1")
TEXT_DARK = colors.HexColor("#1E293B")


def _styled_table(data: List[List[Any]], col_widths: Optional[List[float]] = None) -> Table:
    """Create a consistently styled ReportLab table."""
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY_HEADER),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 7),
                ("TOPPADDING", (0, 0), (-1, 0), 7),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 8),
                ("TEXTCOLOR", (0, 1), (-1, -1), TEXT_DARK),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_GRAY),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 1), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
            ]
        )
    )
    return tbl


def generate_pdf_report(
    df: pd.DataFrame,
    dataset_name: str = "Uploaded Dataset",
    ml_results: Optional[Dict[str, Any]] = None,
    custom_insights: Optional[List[str]] = None,
    save_to_disk: bool = True,
) -> Dict[str, Any]:
    """
    Generate a multi-section PDF analytics report and return bytes + saved file path.
    """
    if df is None or df.empty:
        raise ValueError("Cannot generate report for an empty dataset.")

    profile = get_dataset_profile(df)
    num_stats, cat_stats = get_descriptive_statistics(df)
    outliers = detect_outliers_iqr(df)
    insights = custom_insights if custom_insights else compute_deterministic_insights(df)
    charts = generate_matplotlib_report_charts(df)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title="AI Data Analyst Agent - Automated Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        textColor=NAVY_HEADER,
        spaceAfter=6,
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontSize=10.5,
        textColor=PURPLE_ACCENT,
        spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=PURPLE_ACCENT,
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTextCustom",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=TEXT_DARK,
        spaceAfter=5,
    )

    elements: List[Any] = []
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 1. Header / Title
    elements.append(
        Paragraph("AI Data Analyst Agent – Automated Insight Report", title_style)
    )
    elements.append(
        Paragraph(
            f"Dataset: <b>{dataset_name}</b> &nbsp;|&nbsp; Generated: {generated_at}",
            subtitle_style,
        )
    )

    # 2. Dataset Information & Dimensions
    elements.append(Paragraph("1. Dataset Information & Dimensions", h2_style))
    col_types = profile["column_types"]
    overview_rows = [
        ["Metric", "Value", "Metric", "Value"],
        ["Total Rows", f"{profile['rows']:,}", "Total Columns", f"{profile['columns']:,}"],
        ["Numerical Columns", f"{len(col_types['numerical'])}", "Categorical Columns", f"{len(col_types['categorical'])}"],
        ["Datetime Columns", f"{len(col_types['datetime'])}", "Memory Usage", f"{profile['memory_mb']} MB"],
    ]
    elements.append(_styled_table(overview_rows, col_widths=[1.7 * inch, 1.7 * inch, 1.8 * inch, 2.0 * inch]))
    elements.append(Spacer(1, 8))

    # 3. Data Quality Analysis
    elements.append(Paragraph("2. Data Quality Analysis", h2_style))
    quality_rows = [
        ["Quality Indicator", "Result"],
        ["Missing Cells", f"{profile['total_missing']:,} ({profile['missing_pct']}% of all cells)"],
        ["Duplicate Rows", f"{profile['duplicate_rows']:,} ({profile['duplicate_pct']}% of rows)"],
        ["Rows with IQR Outliers", f"{outliers.get('total_outlier_rows', 0):,} (1.5x IQR rule)"],
    ]
    elements.append(_styled_table(quality_rows, col_widths=[2.6 * inch, 4.6 * inch]))
    elements.append(Spacer(1, 6))

    # Column schema preview (up to 15 columns)
    schema_data = [["Column", "Detected Type", "Non-Null", "Missing %", "Unique"]]
    for item in profile["column_details"][:15]:
        schema_data.append(
            [
                str(item["Column"])[:28],
                item["Detected Type"],
                f"{item['Non-Null']:,}",
                f"{item['Missing %']}%",
                f"{item['Unique Values']:,}",
            ]
        )
    elements.append(_styled_table(schema_data, col_widths=[2.3 * inch, 1.3 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch]))
    elements.append(Spacer(1, 8))

    # 4. Descriptive Statistics
    elements.append(Paragraph("3. Descriptive Statistics", h2_style))
    if not num_stats.empty:
        num_preview = num_stats.reset_index().rename(columns={"index": "Column"})[
            ["Column", "count", "mean", "median", "std", "min", "max"]
        ].head(12)
        stat_rows = [list(num_preview.columns)]
        for _, r in num_preview.iterrows():
            stat_rows.append(
                [
                    str(r["Column"])[:22],
                    f"{int(r['count']):,}",
                    f"{r['mean']:.3f}",
                    f"{r['median']:.3f}",
                    f"{r['std']:.3f}",
                    f"{r['min']:.3f}",
                    f"{r['max']:.3f}",
                ]
            )
        elements.append(
            _styled_table(
                stat_rows,
                col_widths=[1.8 * inch, 0.8 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 0.95 * inch, 0.95 * inch],
            )
        )
    else:
        elements.append(Paragraph("No numerical columns were detected in this dataset.", body_style))
    elements.append(Spacer(1, 8))

    if not cat_stats.empty:
        cat_preview = cat_stats[["Column", "Unique", "Top Value", "Top Freq", "Top %"]].head(10)
        cat_rows = [list(cat_preview.columns)]
        for _, r in cat_preview.iterrows():
            cat_rows.append(
                [
                    str(r["Column"])[:22],
                    f"{int(r['Unique']):,}",
                    str(r["Top Value"])[:22],
                    f"{int(r['Top Freq']):,}",
                    f"{r['Top %']}%",
                ]
            )
        elements.append(_styled_table(cat_rows, col_widths=[1.8 * inch, 1.0 * inch, 2.2 * inch, 1.1 * inch, 1.1 * inch]))
        elements.append(Spacer(1, 8))

    # 5. Key Insights
    elements.append(Paragraph("4. Key Automated Insights", h2_style))
    for idx, ins in enumerate(insights, 1):
        clean_ins = str(ins).replace("**", "")
        elements.append(Paragraph(f"{idx}. {clean_ins}", body_style))
    elements.append(Spacer(1, 8))

    # 6. Visualizations
    if charts:
        elements.append(Paragraph("5. Visual Data Exploration", h2_style))
        for chart_title, png_bytes in charts:
            img_buf = io.BytesIO(png_bytes)
            img = Image(img_buf, width=6.6 * inch, height=3.8 * inch, kind="proportional")
            elements.append(img)
            elements.append(Spacer(1, 8))

    # 7. Machine Learning Evaluation Results (if available)
    if ml_results:
        elements.append(Paragraph("6. Machine Learning Evaluation Results", h2_style))
        elements.append(
            Paragraph(
                f"Task: <b>{ml_results['task_type']}</b> &nbsp;|&nbsp; "
                f"Target Column: <b>{ml_results['target_column']}</b> &nbsp;|&nbsp; "
                f"Train/Test Split: {ml_results['train_samples']} / {ml_results['test_samples']}",
                body_style,
            )
        )
        res_df: pd.DataFrame = ml_results["results_df"]
        ml_rows = [list(res_df.columns)]
        for _, r in res_df.iterrows():
            ml_rows.append([str(r[c]) for c in res_df.columns])
        col_w = [2.2 * inch] + [((7.2 - 2.2) / max(len(res_df.columns) - 1, 1)) * inch] * (len(res_df.columns) - 1)
        elements.append(_styled_table(ml_rows, col_widths=col_w))
        elements.append(Spacer(1, 6))
        clean_exp = str(ml_results.get("explanation", "")).replace("**", "").replace("`", "")
        for para in clean_exp.split("\n\n"):
            if para.strip():
                elements.append(Paragraph(para.strip(), body_style))

    # 8. Final Summary
    section_num = "7" if ml_results else "6"
    elements.append(Paragraph(f"{section_num}. Executive Summary", h2_style))
    summary_text = (
        f"This automated report analyzed <b>{dataset_name}</b> containing {profile['rows']:,} records "
        f"and {profile['columns']} attributes. Data quality checks identified {profile['total_missing']:,} "
        f"missing cells and {profile['duplicate_rows']:,} duplicate rows. "
    )
    if ml_results:
        summary_text += (
            f"For predictive modeling on '{ml_results['target_column']}' ({ml_results['task_type']}), "
            f"<b>{ml_results['best_model_name']}</b> ranked highest across the evaluated scikit-learn pipelines."
        )
    else:
        summary_text += (
            "Use the Data Cleaning, Interactive Visualization, and Machine Learning modules in the "
            "application to refine features and benchmark predictive models."
        )
    elements.append(Paragraph(summary_text, body_style))

    doc.build(elements)
    pdf_bytes = buffer.getvalue()

    saved_path: Optional[str] = None
    if save_to_disk:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(ch if ch.isalnum() else "_" for ch in Path(dataset_name).stem)[:30] or "dataset"
        out_file = REPORTS_DIR / f"report_{safe_name}_{ts}.pdf"
        out_file.write_bytes(pdf_bytes)
        saved_path = str(out_file)

    return {"pdf_bytes": pdf_bytes, "saved_path": saved_path}

