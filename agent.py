"""
agent.py
Intelligent AI Data Analyst Agent powered by the Groq API (openai/gpt-oss-20b)
using controlled, schema-validated tool calling over real Pandas computations.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

from data_analyzer import (
    VALID_AGG_FUNCTIONS,
    VALID_CORR_METHODS,
    VALID_FILTER_OPERATORS,
    detect_column_types,
    tool_calculate_correlation,
    tool_calculate_statistics,
    tool_detect_missing_values,
    tool_filter_dataset,
    tool_get_column_information,
    tool_get_dataset_summary,
    tool_group_and_aggregate,
    tool_identify_outliers,
)
from visualization import SUPPORTED_CHART_TYPES, create_plotly_chart

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = "openai/gpt-oss-20b"
MAX_TOOL_ITERATIONS = 6


def _load_env_config() -> Tuple[str, str]:
    """Load Groq API key and model name from .env without exposing secrets."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    model = (os.getenv("GROQ_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    return api_key, model


def is_api_key_configured() -> bool:
    """Return True if a non-placeholder GROQ_API_KEY is present."""
    api_key, _ = _load_env_config()
    if not api_key:
        return False
    placeholder_tokens = ("your_groq_api_key", "paste_", "replace_", "example", "xxx")
    lowered = api_key.lower()
    return not any(tok in lowered for tok in placeholder_tokens)


# ---------------------------------------------------------------------------
# Groq Tool Definitions (JSON Schemas)
# ---------------------------------------------------------------------------

AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_dataset_summary",
            "description": (
                "Get an overall summary of the uploaded dataset including row/column counts, "
                "column types, missing value totals, duplicate count, and descriptive statistics."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_column_information",
            "description": (
                "Get detailed schema, dtype, missing count, unique count, and top values "
                "for a specific column or all columns."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column_name": {
                        "type": "string",
                        "description": "Optional column name. Omit to inspect all columns.",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_statistics",
            "description": (
                "Calculate exact numerical statistics (mean, median, std, min, max, quartiles, sum, skewness) "
                "or categorical frequency counts for a specific column."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column_name": {
                        "type": "string",
                        "description": "Exact name of the column to analyze.",
                    },
                    "metrics": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional subset of metrics: count, sum, mean, median, std, variance, min, q25, q75, max, iqr, skewness.",
                    },
                },
                "required": ["column_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "filter_dataset",
            "description": (
                "Filter rows in the dataset by a column condition and return matching row counts and a preview."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column_name": {"type": "string", "description": "Column to filter on."},
                    "operator": {
                        "type": "string",
                        "enum": sorted(VALID_FILTER_OPERATORS),
                        "description": "Comparison operator.",
                    },
                    "value": {
                        "description": "Comparison value (number or string; omit for isna/notna)."
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum preview rows to return (1-50, default 20).",
                    },
                },
                "required": ["column_name", "operator"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "group_and_aggregate",
            "description": (
                "Group the dataset by a categorical/date column and aggregate a target column "
                "(e.g. total sales by product, average revenue by region)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "group_by": {"type": "string", "description": "Column to group by."},
                    "agg_column": {"type": "string", "description": "Column to aggregate."},
                    "agg_func": {
                        "type": "string",
                        "enum": sorted(VALID_AGG_FUNCTIONS),
                        "description": "Aggregation function (default: mean).",
                    },
                    "sort_desc": {
                        "type": "boolean",
                        "description": "Sort results descending (true for highest first).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max groups to return (1-50, default 15).",
                    },
                },
                "required": ["group_by", "agg_column"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_correlation",
            "description": (
                "Compute correlation matrix and strongest correlated pairs across numerical columns."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional list of numerical columns to correlate.",
                    },
                    "method": {
                        "type": "string",
                        "enum": sorted(VALID_CORR_METHODS),
                        "description": "Correlation method (default: pearson).",
                    },
                    "target_column": {
                        "type": "string",
                        "description": "Optional numerical target column to rank correlations against.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_missing_values",
            "description": "Identify all columns containing missing/null values with exact counts and percentages.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "identify_outliers",
            "description": (
                "Detect unusual values / statistical outliers in numerical columns using IQR or Z-score."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "column_name": {
                        "type": "string",
                        "description": "Optional numerical column. Omit to check all numerical columns.",
                    },
                    "method": {
                        "type": "string",
                        "enum": ["iqr", "zscore"],
                        "description": "Detection method (default: iqr).",
                    },
                    "threshold": {
                        "type": "number",
                        "description": "IQR multiplier (default 1.5) or Z-score threshold (default 3.0).",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_visualization",
            "description": (
                "Generate an interactive Plotly visualization to display in the chat interface."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chart_type": {
                        "type": "string",
                        "enum": SUPPORTED_CHART_TYPES,
                        "description": "Chart type to render.",
                    },
                    "x": {"type": "string", "description": "Column name for X-axis (or category)."},
                    "y": {"type": "string", "description": "Column name for Y-axis (numerical)."},
                    "color": {"type": "string", "description": "Optional grouping column for color."},
                    "agg_func": {
                        "type": "string",
                        "enum": ["sum", "mean", "median", "count", "max", "min"],
                        "description": "Aggregation for bar/line/pie charts (default: sum or mean).",
                    },
                    "title": {"type": "string", "description": "Descriptive chart title."},
                },
                "required": ["chart_type"],
            },
        },
    },
]


class DataAnalystAgent:
    """
    Tool-calling AI Data Analyst Agent backed by Groq API (`openai/gpt-oss-20b`)
    and deterministic Pandas analysis tools.
    """

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None) -> None:
        env_key, env_model = _load_env_config()
        self.api_key = (api_key or env_key).strip()
        self.model = (model or env_model or DEFAULT_MODEL).strip()
        self.client: Optional[Groq] = (
            Groq(api_key=self.api_key, timeout=25.0) if self.api_key else None
        )

    def _build_system_prompt(self, df: pd.DataFrame) -> str:
        col_types = detect_column_types(df)
        schema_lines = [f"- {col} ({df[col].dtype})" for col in df.columns[:35]]
        if len(df.columns) > 35:
            schema_lines.append(f"... and {len(df.columns) - 35} more columns.")
        schema_text = "\n".join(schema_lines)

        return (
            "You are an expert AI Data Analyst Agent.\n"
            "You analyze the user's uploaded dataset strictly using the provided analytical tools.\n\n"
            "STRICT RULES:\n"
            "1. NEVER invent, estimate, or hallucinate numbers, column names, correlations, or insights.\n"
            "2. Always call one or more tools to compute exact results from the dataset before answering.\n"
            "3. Explain findings in clear, simple English with exact figures returned by the tools.\n"
            "4. When a chart helps illustrate trends, comparisons, distributions, outliers, or correlations, "
            "call `generate_visualization` so the user sees an interactive chart in the chat.\n"
            "5. Only reference exact column names present in the dataset schema below.\n\n"
            f"DATASET OVERVIEW:\n"
            f"- Rows: {df.shape[0]}, Columns: {df.shape[1]}\n"
            f"- Numerical ({len(col_types['numerical'])}): {col_types['numerical'][:20]}\n"
            f"- Categorical ({len(col_types['categorical'])}): {col_types['categorical'][:15]}\n"
            f"- Datetime ({len(col_types['datetime'])}): {col_types['datetime'][:10]}\n"
            f"- Boolean ({len(col_types['boolean'])}): {col_types['boolean'][:10]}\n\n"
            f"COLUMNS & DTYPES:\n{schema_text}"
        )

    def _validate_and_execute_tool(
        self,
        tool_name: str,
        raw_args: str,
        df: pd.DataFrame,
        charts_out: List[go.Figure],
    ) -> Dict[str, Any]:
        """Parse, validate, and execute a single whitelisted analytical tool."""
        try:
            args = json.loads(raw_args) if raw_args else {}
            if not isinstance(args, dict):
                return {"error": "Tool arguments must be a JSON object."}
        except json.JSONDecodeError as exc:
            return {"error": f"Invalid JSON arguments for tool '{tool_name}': {exc}"}

        if tool_name == "get_dataset_summary":
            res = tool_get_dataset_summary(df)
            if len(res.get("numerical_summary", [])) > 8:
                res["numerical_summary"] = res["numerical_summary"][:8]
                res["numerical_note"] = "Showing first 8 numerical columns; call calculate_statistics for others."
            if len(res.get("categorical_summary", [])) > 8:
                res["categorical_summary"] = res["categorical_summary"][:8]
                res["categorical_note"] = "Showing first 8 categorical columns; call get_column_information for others."
            return res

        if tool_name == "get_column_information":
            col = args.get("column_name")
            if col is not None and not isinstance(col, str):
                return {"error": "'column_name' must be a string."}
            res = tool_get_column_information(df, column_name=col)
            if col in (None, "") and len(res.get("columns", [])) > 20:
                res["columns"] = res["columns"][:20]
                res["note"] = "Showing first 20 columns; pass a specific column_name for details."
            return res

        if tool_name == "calculate_statistics":
            col = args.get("column_name")
            if not isinstance(col, str) or not col:
                return {"error": "'column_name' is required and must be a non-empty string."}
            metrics = args.get("metrics")
            if metrics is not None and not isinstance(metrics, list):
                metrics = None
            return tool_calculate_statistics(df, column_name=col, metrics=metrics)

        if tool_name == "filter_dataset":
            col = args.get("column_name")
            op = args.get("operator")
            val = args.get("value")
            limit = args.get("limit", 20)
            if not isinstance(col, str) or not isinstance(op, str):
                return {"error": "'column_name' and 'operator' must be strings."}
            try:
                limit_int = int(limit)
            except (TypeError, ValueError):
                limit_int = 20
            return tool_filter_dataset(df, column_name=col, operator=op, value=val, limit=limit_int)

        if tool_name == "group_and_aggregate":
            group_by = args.get("group_by")
            agg_col = args.get("agg_column")
            agg_func = args.get("agg_func", "mean")
            sort_desc = bool(args.get("sort_desc", True))
            limit = args.get("limit", 15)
            if not isinstance(group_by, str) or not isinstance(agg_col, str):
                return {"error": "'group_by' and 'agg_column' must be strings."}
            if not isinstance(agg_func, str):
                agg_func = "mean"
            try:
                limit_int = int(limit)
            except (TypeError, ValueError):
                limit_int = 15
            return tool_group_and_aggregate(
                df,
                group_by=group_by,
                agg_column=agg_col,
                agg_func=agg_func,
                sort_desc=sort_desc,
                limit=limit_int,
            )

        if tool_name == "calculate_correlation":
            cols = args.get("columns")
            method = args.get("method", "pearson")
            target = args.get("target_column")
            if cols is not None and not isinstance(cols, list):
                cols = None
            if not isinstance(method, str):
                method = "pearson"
            if target is not None and not isinstance(target, str):
                target = None
            res = tool_calculate_correlation(df, columns=cols, method=method, target_column=target)
            matrix = res.get("correlation_matrix")
            if isinstance(matrix, dict) and len(matrix) > 10:
                res.pop("correlation_matrix", None)
                res["note"] = "Full N×N matrix omitted for >10 columns; top_correlated_pairs provided."
            return res

        if tool_name == "detect_missing_values":
            return tool_detect_missing_values(df)

        if tool_name == "identify_outliers":
            col = args.get("column_name")
            method = args.get("method", "iqr")
            threshold = args.get("threshold", 1.5)
            if col is not None and not isinstance(col, str):
                col = None
            if not isinstance(method, str):
                method = "iqr"
            try:
                thresh_float = float(threshold)
            except (TypeError, ValueError):
                thresh_float = 1.5
            return tool_identify_outliers(df, column_name=col, method=method, threshold=thresh_float)

        if tool_name == "generate_visualization":
            chart_type = args.get("chart_type")
            x = args.get("x")
            y = args.get("y")
            color = args.get("color")
            agg_func = args.get("agg_func", "sum")
            title = args.get("title")
            if not isinstance(chart_type, str):
                return {"error": "'chart_type' must be a string."}
            fig, err = create_plotly_chart(
                df,
                chart_type=chart_type,
                x=x if isinstance(x, str) else None,
                y=y if isinstance(y, str) else None,
                color=color if isinstance(color, str) else None,
                agg_func=agg_func if isinstance(agg_func, str) else "sum",
                title=title if isinstance(title, str) else None,
            )
            if err or fig is None:
                return {"error": err or "Could not build chart."}
            charts_out.append(fig)
            return {
                "status": "success",
                "chart_type": chart_type,
                "x": x,
                "y": y,
                "color": color,
                "title": fig.layout.title.text if fig.layout.title else title,
                "note": "Chart has been generated and attached to the chat response.",
            }

        return {"error": f"Unknown tool '{tool_name}'. Execution rejected."}

    def run_query(
        self,
        user_query: str,
        df: pd.DataFrame,
        chat_history: Optional[List[Dict[str, str]]] = None,
        max_iterations: int = MAX_TOOL_ITERATIONS,
    ) -> Dict[str, Any]:
        """
        Execute a natural-language data analysis query with a controlled tool-calling loop.

        Returns a dict containing:
          - answer: str
          - charts: List[go.Figure]
          - tool_trace: List[Dict[str, Any]]
          - error: Optional[str]
        """
        if df is None or df.empty:
            return {
                "answer": "Please upload a valid, non-empty dataset before asking analysis questions.",
                "charts": [],
                "tool_trace": [],
                "error": "No dataset loaded.",
            }

        if not self.client or not is_api_key_configured():
            return self._run_offline_query(user_query, df)

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt(df)}
        ]

        # Include recent conversation turns (text only, bounded length) for context continuity
        if chat_history:
            for msg in chat_history[-4:]:
                role = msg.get("role")
                content = msg.get("content")
                if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
                    messages.append({"role": role, "content": content.strip()[:800]})

        messages.append({"role": "user", "content": user_query.strip()})

        charts: List[go.Figure] = []
        tool_trace: List[Dict[str, Any]] = []

        for iteration in range(1, max_iterations + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=AGENT_TOOLS,
                    tool_choice="auto",
                    temperature=0.1,
                    max_tokens=1600,
                )
            except AuthenticationError:
                return {
                    "answer": "Authentication failed with the Groq API. Please check that `GROQ_API_KEY` in `.env` is valid.",
                    "charts": charts,
                    "tool_trace": tool_trace,
                    "error": "AuthenticationError",
                }
            except RateLimitError:
                return self._run_offline_query(
                    user_query,
                    df,
                    notice="Groq API rate limit temporarily reached — answered instantly via Local Pandas Tool Engine.",
                )
            except APIConnectionError:
                return self._run_offline_query(
                    user_query,
                    df,
                    notice="Groq API unreachable — answered via Local Pandas Tool Engine.",
                )
            except APIStatusError as exc:
                return self._run_offline_query(
                    user_query,
                    df,
                    notice=f"Groq API returned status {exc.status_code} — answered via Local Pandas Tool Engine.",
                )
            except Exception:
                return self._run_offline_query(
                    user_query,
                    df,
                    notice="Switched to Local Pandas Tool Engine for this query.",
                )

            choice = response.choices[0]
            assistant_msg = choice.message
            tool_calls = getattr(assistant_msg, "tool_calls", None) or []

            if not tool_calls:
                final_text = (assistant_msg.content or "").strip()
                if not final_text:
                    final_text = "Analysis completed, though the model returned an empty summary."
                return {
                    "answer": final_text,
                    "charts": charts,
                    "tool_trace": tool_trace,
                    "error": None,
                }

            # Record assistant message with tool_calls
            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )

            # Execute each validated tool call
            for tc in tool_calls:
                fn_name = tc.function.name
                raw_args = tc.function.arguments or "{}"
                result = self._validate_and_execute_tool(fn_name, raw_args, df, charts)
                result_json = json.dumps(result, default=str)

                # Truncate overly large tool outputs cleanly as valid JSON to protect TPM limits
                if len(result_json) > 4500:
                    result_json = json.dumps(
                        {"truncated": True, "preview": result_json[:4000]},
                        default=str,
                    )

                tool_trace.append(
                    {
                        "iteration": iteration,
                        "tool": fn_name,
                        "arguments": raw_args,
                        "result_preview": result_json[:400],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": fn_name,
                        "content": result_json,
                    }
                )

        # Max iterations reached: force one final synthesis without tool calls
        try:
            messages.append(
                {
                    "role": "user",
                    "content": "Using the tool outputs already gathered, provide a concise, accurate final answer.",
                }
            )
            final_resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.1,
                max_tokens=1500,
            )
            final_text = (final_resp.choices[0].message.content or "").strip()
        except Exception:
            final_text = (
                "Reached maximum tool-calling iterations. Please inspect the executed tool trace "
                "or ask a more specific question."
            )

        return {
            "answer": final_text,
            "charts": charts,
            "tool_trace": tool_trace,
            "error": None,
        }

    def _run_offline_query(
        self,
        user_query: str,
        df: pd.DataFrame,
        notice: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Deterministic Pandas tool-routing fallback when GROQ_API_KEY is missing or unavailable.
        Executes real validated analytical tools and generates charts with zero hallucinations.
        """
        q = (user_query or "").lower()
        col_types = detect_column_types(df)
        num_cols = [c for c in col_types["numerical"] if c not in col_types["identifier"]]
        cat_cols = [c for c in col_types["categorical"] if c not in col_types["identifier"]]
        dt_cols = col_types["datetime"]

        mentioned_num = [c for c in num_cols if c.lower() in q]
        mentioned_cat = [c for c in cat_cols if c.lower() in q]

        charts: List[go.Figure] = []
        tool_trace: List[Dict[str, Any]] = []
        sections: List[str] = []

        def _record_tool(name: str, args: Dict[str, Any], res: Dict[str, Any]) -> None:
            tool_trace.append(
                {
                    "iteration": 1,
                    "tool": name,
                    "arguments": json.dumps(args),
                    "result_preview": json.dumps(res, default=str)[:400],
                }
            )

        if any(k in q for k in ("missing", "null", "nan", "incomplete", "empty")):
            res = tool_detect_missing_values(df)
            _record_tool("detect_missing_values", {}, res)
            if res["total_missing_cells"] == 0:
                sections.append("**Missing Values Audit:** Zero missing values detected across all columns.")
            else:
                total_cells = max(int(df.shape[0] * df.shape[1]), 1)
                miss_pct = round((res["total_missing_cells"] / total_cells) * 100, 2)
                lines = [
                    f"**Missing Values Audit:** Found **{res['total_missing_cells']:,}** missing cells "
                    f"({miss_pct}%) across **{res['columns_with_missing_count']}** column(s):"
                ]
                for item in res["columns_with_missing"][:8]:
                    lines.append(
                        f"- `{item['column']}`: **{item['missing_count']:,}** missing ({item['missing_percentage']}%)"
                    )
                sections.append("\n".join(lines))

        elif any(k in q for k in ("correlat", "relationship", "heatmap", "associat")):
            res = tool_calculate_correlation(df)
            _record_tool("calculate_correlation", {"method": "pearson"}, res)
            pairs = res.get("top_correlated_pairs") or []
            if pairs:
                lines = ["**Top Linear Correlations (Pearson):**"]
                for p in pairs[:5]:
                    lines.append(f"- `{p['column_1']}` ↔ `{p['column_2']}`: **r = {p['correlation']}**")
                sections.append("\n".join(lines))
                fig, _ = create_plotly_chart(df, chart_type="heatmap", title="Numerical Feature Correlation Heatmap")
                if fig is not None:
                    charts.append(fig)
            else:
                sections.append("At least two numerical columns are required to compute correlations.")

        elif any(k in q for k in ("outlier", "unusual", "anomal", "extreme", "iqr")):
            res = tool_identify_outliers(df)
            _record_tool("identify_outliers", {"multiplier": 1.5}, res)
            lines = [
                f"**Outlier Detection (1.5× IQR):** Found **{res.get('total_outlier_rows', 0):,}** row(s) containing outlier values."
            ]
            sorted_cols = sorted(
                (res.get("columns") or {}).items(),
                key=lambda kv: kv[1]["outlier_count"],
                reverse=True,
            )
            for col_name, info in sorted_cols[:6]:
                if info["outlier_count"] > 0:
                    lines.append(
                        f"- `{col_name}`: **{info['outlier_count']}** outliers ({info['outlier_pct']}%) "
                        f"outside `[{info['lower_bound']}, {info['upper_bound']}]`"
                    )
            sections.append("\n".join(lines))
            target_num = mentioned_num[0] if mentioned_num else (num_cols[0] if num_cols else None)
            if target_num:
                fig, _ = create_plotly_chart(
                    df,
                    chart_type="box",
                    x=mentioned_cat[0] if mentioned_cat else (cat_cols[0] if cat_cols else None),
                    y=target_num,
                    title=f"Outlier Spread for {target_num}",
                )
                if fig is not None:
                    charts.append(fig)

        elif any(k in q for k in ("trend", "over time", "date", "time", "month", "year", "growth")) and dt_cols and num_cols:
            x_col = dt_cols[0]
            y_col = mentioned_num[0] if mentioned_num else num_cols[0]
            fig, _ = create_plotly_chart(
                df,
                chart_type="line",
                x=x_col,
                y=y_col,
                agg_func="sum",
                title=f"{y_col} Trend Over {x_col}",
            )
            _record_tool("generate_visualization", {"chart_type": "line", "x": x_col, "y": y_col}, {"status": "ok"})
            if fig is not None:
                charts.append(fig)
            stats_res = tool_calculate_statistics(df, column_name=y_col)
            _record_tool("calculate_statistics", {"column_name": y_col}, stats_res)
            col_s = stats_res.get("statistics", {})
            sections.append(
                f"**Time-Series Trend (`{y_col}` over `{x_col}`):**\n"
                f"- Mean: **{col_s.get('mean')}** · Median: **{col_s.get('median')}** · "
                f"Range: **{col_s.get('min')}** to **{col_s.get('max')}**"
            )

        elif any(k in q for k in ("group", "compare", "by ", "top ", "highest", "lowest", "breakdown")) and cat_cols and num_cols:
            grp_col = mentioned_cat[0] if mentioned_cat else cat_cols[0]
            val_col = mentioned_num[0] if mentioned_num else num_cols[0]
            agg = "mean" if any(w in q for w in ("average", "avg", "mean")) else "sum"
            res = tool_group_and_aggregate(df, group_by=grp_col, agg_column=val_col, agg_func=agg, limit=10)
            _record_tool(
                "group_and_aggregate",
                {"group_by": grp_col, "agg_column": val_col, "agg_func": agg, "limit": 10},
                res,
            )
            rows = res.get("results") or []
            lines = [f"**{agg.title()} of `{val_col}` by `{grp_col}` (Top {len(rows)}):**"]
            for row in rows[:8]:
                lines.append(f"- **{row.get(grp_col)}**: `{row.get(f'{agg}_{val_col}', row.get(val_col))}`")
            sections.append("\n".join(lines))
            fig, _ = create_plotly_chart(
                df,
                chart_type="bar",
                x=grp_col,
                y=val_col,
                agg_func=agg,
                title=f"{agg.title()} of {val_col} by {grp_col}",
            )
            if fig is not None:
                charts.append(fig)

        else:
            # Comprehensive automated summary & insights
            summary = tool_get_dataset_summary(df)
            _record_tool("get_dataset_summary", {}, summary)
            insights = compute_deterministic_insights(df)
            lines = [
                f"**Dataset Executive Summary ({summary['rows']:,} rows × {summary['columns']} columns):**"
            ]
            for ins in insights:
                lines.append(f"- {ins}")
            if mentioned_num or num_cols:
                target_cols = (mentioned_num or num_cols)[:4]
                num_lines: List[str] = []
                for cname in target_cols:
                    stats_res = tool_calculate_statistics(df, column_name=cname)
                    _record_tool("calculate_statistics", {"column_name": cname}, stats_res)
                    st_vals = stats_res.get("statistics") or {}
                    if st_vals:
                        num_lines.append(
                            f"- `{cname}`: Mean = **{st_vals.get('mean')}**, Median = **{st_vals.get('median')}**, "
                            f"Min = **{st_vals.get('min')}**, Max = **{st_vals.get('max')}**"
                        )
                if num_lines:
                    lines.append("\n**Key Numerical Metrics:**")
                    lines.extend(num_lines)
            sections.append("\n".join(lines))
            if cat_cols and num_cols:
                fig, _ = create_plotly_chart(
                    df,
                    chart_type="bar",
                    x=cat_cols[0],
                    y=num_cols[0],
                    agg_func="sum",
                    title=f"Total {num_cols[0]} by {cat_cols[0]}",
                )
                if fig is not None:
                    charts.append(fig)

        note_text = notice or "Executed via **Zero-Hallucination Local Pandas Tool Engine**."
        footer = f"\n\n---\n*{note_text}*"
        return {
            "answer": "\n\n".join(sections) + footer,
            "charts": charts,
            "tool_trace": tool_trace,
            "error": None,
        }


def compute_deterministic_insights(df: pd.DataFrame) -> List[str]:
    """
    Compute factual, zero-hallucination statistical insights directly from Pandas
    for display on the Dashboard and in automated PDF reports.
    """
    if df is None or df.empty:
        return ["No dataset loaded."]

    insights: List[str] = []
    summary = tool_get_dataset_summary(df)
    insights.append(
        f"Dataset contains {summary['rows']:,} rows and {summary['columns']} columns "
        f"({len(summary['column_types']['numerical'])} numerical, "
        f"{len(summary['column_types']['categorical'])} categorical, "
        f"{len(summary['column_types']['datetime'])} datetime)."
    )

    if summary["total_missing_cells"] > 0:
        missing_info = tool_detect_missing_values(df)
        top_missing = missing_info["columns_with_missing"][:3]
        cols_desc = ", ".join(
            f"{m['column']} ({m['missing_count']} / {m['missing_percentage']}%)"
            for m in top_missing
        )
        insights.append(
            f"Data quality alert: {summary['total_missing_cells']:,} missing cells ({summary['missing_percentage']}%) "
            f"detected across {missing_info['columns_with_missing_count']} column(s). Highest missingness: {cols_desc}."
        )
    else:
        insights.append("Data completeness: No missing values detected across any column.")

    if summary["duplicate_rows"] > 0:
        insights.append(
            f"Duplicate records: {summary['duplicate_rows']:,} exact duplicate rows found."
        )

    # Strongest correlation insight
    corr_info = tool_calculate_correlation(df)
    if "top_correlated_pairs" in corr_info and corr_info["top_correlated_pairs"]:
        top_pair = corr_info["top_correlated_pairs"][0]
        insights.append(
            f"Strongest linear relationship: '{top_pair['column_1']}' and '{top_pair['column_2']}' "
            f"(Pearson r = {top_pair['correlation']})."
        )

    # Outlier insight
    outliers = tool_identify_outliers(df)
    if "total_outlier_rows" in outliers and outliers["total_outlier_rows"] > 0:
        col_outliers = sorted(
            outliers["columns"].items(),
            key=lambda kv: kv[1]["outlier_count"],
            reverse=True,
        )
        if col_outliers:
            top_col, stats = col_outliers[0]
            insights.append(
                f"Outliers detected (IQR 1.5x): {outliers['total_outlier_rows']:,} rows contain outliers; "
                f"'{top_col}' has the most ({stats['outlier_count']} values, {stats['outlier_pct']}%)."
            )

    return insights


def compute_data_health_score(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute a deterministic 0-100 Data Quality Health Score, letter grade,
    and actionable remediation suggestions based on completeness, duplicates,
    and outlier density.
    """
    if df is None or df.empty:
        return {
            "score": 0,
            "grade": "N/A",
            "status": "No Dataset",
            "completeness_pct": 0.0,
            "duplicate_pct": 0.0,
            "outlier_pct": 0.0,
            "recommendations": ["Upload a dataset to compute health diagnostics."],
        }

    total_cells = max(int(df.shape[0] * df.shape[1]), 1)
    missing_cells = int(df.isna().sum().sum())
    completeness_pct = round((1.0 - (missing_cells / total_cells)) * 100.0, 2)

    dup_rows = int(df.duplicated().sum())
    duplicate_pct = round((dup_rows / max(len(df), 1)) * 100.0, 2)

    outliers_info = tool_identify_outliers(df)
    outlier_rows = int(outliers_info.get("total_outlier_rows", 0))
    outlier_pct = round((outlier_rows / max(len(df), 1)) * 100.0, 2)

    # Weighted deduction: completeness (50 pts), duplicates (30 pts), outliers (20 pts capped)
    missing_penalty = min(50.0, (100.0 - completeness_pct) * 1.6)
    dup_penalty = min(30.0, duplicate_pct * 2.0)
    outlier_penalty = min(20.0, outlier_pct * 0.6)
    score = int(round(max(0.0, 100.0 - missing_penalty - dup_penalty - outlier_penalty)))

    if score >= 92:
        grade, status = "A+", "Production Ready"
    elif score >= 84:
        grade, status = "A", "Healthy"
    elif score >= 72:
        grade, status = "B", "Needs Light Cleaning"
    elif score >= 58:
        grade, status = "C", "Moderate Issues"
    else:
        grade, status = "D", "Cleaning Recommended"

    recs: List[str] = []
    if missing_cells > 0:
        recs.append(f"Impute {missing_cells:,} missing cell(s) ({100 - completeness_pct:.2f}% incomplete).")
    if dup_rows > 0:
        recs.append(f"Remove {dup_rows:,} duplicate row(s) to prevent skewed aggregations.")
    if outlier_rows > 0:
        recs.append(f"Review or winsorize {outlier_rows:,} IQR outlier row(s) ({outlier_pct:.1f}%).")
    if not recs:
        recs.append("Dataset passes completeness, uniqueness, and outlier checks with minimal friction.")

    return {
        "score": score,
        "grade": grade,
        "status": status,
        "completeness_pct": completeness_pct,
        "duplicate_pct": duplicate_pct,
        "outlier_pct": outlier_pct,
        "recommendations": recs,
    }
