import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from datasets.models import AnalysisConfig
from .services import (
    _bar_aggregation_method,
    _bar_colors,
    _numeric_analysis_columns,
    _rating_y_axis_range,
)


def render_pdf_charts(df: pd.DataFrame, config: AnalysisConfig | None) -> list[tuple[str, io.BytesIO]]:
    """Generate high-DPI PNG charts via Matplotlib strictly from the active/filtered DataFrame."""
    images: list[tuple[str, io.BytesIO]] = []
    if df.empty:
        return images

    num_cols = _numeric_analysis_columns(df)
    metric_col = config.primary_metric if (config and config.primary_metric in df.columns and pd.api.types.is_numeric_dtype(df[config.primary_metric])) else (num_cols[0] if num_cols else '')
    sec_col = config.secondary_metric if (config and config.secondary_metric in df.columns and config.secondary_metric != metric_col and pd.api.types.is_numeric_dtype(df[config.secondary_metric])) else (num_cols[1] if len(num_cols) > 1 else '')
    date_col = config.date_column if (config and config.date_column in df.columns) else ''
    cat_col = config.category_column if (config and config.category_column in df.columns) else ''
    reg_col = config.region_column if (config and config.region_column in df.columns) else ''
    group_col = cat_col or reg_col

    plt.rcParams.update({
        'axes.edgecolor': '#CBD5E1',
        'axes.linewidth': 0.8,
        'font.size': 9,
    })

    # 1. Line Chart if date_col exists with >= 2 unique dates
    if date_col:
        dt_df = df.copy()
        dt_df['_dt'] = pd.to_datetime(dt_df[date_col], errors='coerce')
        dt_df = dt_df.dropna(subset=['_dt']).sort_values('_dt')
        if dt_df['_dt'].nunique() >= 2:
            span = (dt_df['_dt'].max() - dt_df['_dt'].min()).days
            if span > 120:
                dt_df['_bucket'] = dt_df['_dt'].dt.to_period('M').dt.to_timestamp()
            else:
                dt_df['_bucket'] = dt_df['_dt'].dt.floor('D')
            if metric_col:
                agg = dt_df.groupby('_bucket')[metric_col].agg(_bar_aggregation_method(metric_col))
                y_label = metric_col
            else:
                agg = dt_df.groupby('_bucket').size()
                y_label = 'Jumlah Record'

            fig, ax = plt.subplots(figsize=(6.5, 2.8), dpi=150)
            ax.plot(agg.index, agg.values, marker='o', color='#1D4ED8', linewidth=2, markersize=4)
            rating_range = _rating_y_axis_range(metric_col, dt_df[metric_col]) if metric_col else None
            if rating_range:
                ax.set_ylim(rating_range)
            ax.set_title(f'Tren {y_label} Berdasarkan {date_col}', fontsize=10, fontweight='bold', color='#0F172A')
            ax.set_ylabel(y_label)
            ax.grid(True, linestyle='--', alpha=0.4)
            fig.autofmt_xdate()
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format='png')
            plt.close(fig)
            buf.seek(0)
            images.append((f'Line Chart: Tren {y_label}', buf))

    # 2. Bar Chart if group_col exists
    if group_col:
        if metric_col:
            aggregation_method = _bar_aggregation_method(metric_col)
            bar_s = (
                df.groupby(group_col)[metric_col]
                .agg(aggregation_method)
                .sort_values(ascending=False)
                .head(10)
            )
            y_label = f'Rata-rata {metric_col}' if aggregation_method == 'mean' else f'Total {metric_col}'
        else:
            bar_s = df[group_col].fillna('Tidak Diketahui').astype(str).value_counts().head(10)
            y_label = 'Jumlah Record'

        if len(bar_s) > 0:
            fig, ax = plt.subplots(figsize=(6.5, 2.8), dpi=150)
            ax.bar([str(x)[:18] for x in bar_s.index], bar_s.values, color=_bar_colors(bar_s, '#2563EB'))
            ax.set_title(f'Perbandingan {y_label} per {group_col}', fontsize=10, fontweight='bold', color='#0F172A')
            ax.set_ylabel(y_label)
            ax.grid(axis='y', linestyle='--', alpha=0.4)
            plt.xticks(rotation=25, ha='right')
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format='png')
            plt.close(fig)
            buf.seek(0)
            images.append((f'Bar Chart: {y_label} per {group_col}', buf))

    # 3. Histogram if metric_col exists
    if metric_col and df[metric_col].dropna().nunique() >= 2:
        vals = df[metric_col].dropna().astype(float)
        fig, ax = plt.subplots(figsize=(6.5, 2.6), dpi=150)
        ax.hist(vals, bins=min(25, max(8, int(np.sqrt(len(vals))))), color='#1E40AF', edgecolor='white')
        ax.axvline(vals.mean(), color='#D97706', linestyle='--', linewidth=1.5, label=f'Mean: {vals.mean():,.2f}')
        ax.set_title(f'Distribusi {metric_col}', fontsize=10, fontweight='bold', color='#0F172A')
        ax.set_xlabel(metric_col)
        ax.set_ylabel('Frekuensi')
        ax.legend()
        fig.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        plt.close(fig)
        buf.seek(0)
        images.append((f'Histogram: Distribusi {metric_col}', buf))

    # 4. Scatter Plot if >= 2 numeric columns
    if metric_col and sec_col:
        sc = df[[metric_col, sec_col]].dropna()
        if len(sc) >= 3:
            r_val = sc[metric_col].corr(sc[sec_col])
            r_str = f'r = {r_val:.3f}' if pd.notna(r_val) else 'r = N/A'
            fig, ax = plt.subplots(figsize=(6.5, 2.6), dpi=150)
            ax.scatter(sc[metric_col], sc[sec_col], color='#0EA5E9', alpha=0.7, s=24)
            ax.set_title(f'Keterkaitan {metric_col} vs {sec_col} ({r_str})', fontsize=10, fontweight='bold', color='#0F172A')
            ax.set_xlabel(metric_col)
            ax.set_ylabel(sec_col)
            ax.grid(True, linestyle='--', alpha=0.4)
            fig.tight_layout()
            buf = io.BytesIO()
            fig.savefig(buf, format='png')
            plt.close(fig)
            buf.seek(0)
            images.append((f'Scatter Plot: {metric_col} vs {sec_col}', buf))

    return images
