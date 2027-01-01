from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from datasets.models import AnalysisConfig, Dataset
from datasets.services import ID_HINTS, load_dataset_dataframe


PALETTE = ['#1D4ED8', '#0EA5E9', '#0F172A', '#0D9488', '#3B82F6', '#6366F1', '#D97706', '#64748B']


def format_number(val: float | int | None, decimals: int = 2) -> str:
    """Format numeric values cleanly with thousand separators."""
    if val is None or pd.isna(val):
        return '-'
    num = float(val)
    if abs(num) >= 1_000_000_000:
        return f'{num / 1_000_000_000:,.2f} M'
    if abs(num - round(num)) < 1e-9:
        return f'{int(round(num)):,}'
    return f'{num:,.{decimals}f}'


def _numeric_analysis_columns(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            lower = c.lower()
            if any(h == lower or lower.endswith(f'_{h}') or lower.startswith(f'{h}_') for h in ID_HINTS):
                continue
            cols.append(c)
    # Fallback: include all numeric columns if all were skipped as IDs
    if not cols:
        cols = [
            c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
        ]
    return cols


def _bar_aggregation_method(metric_col: str) -> str:
    return 'mean' if 'rating' in metric_col.casefold() else 'sum'


def _bar_colors(values: pd.Series, base_color: str) -> list[str]:
    highest = values.max()
    return ['#D97706' if value == highest else base_color for value in values]


def _rating_y_axis_range(metric_col: str, values: pd.Series) -> tuple[int, int] | None:
    if 'rating' not in metric_col.casefold():
        return None
    return (0, 5)


def _valid_rating_series(series: pd.Series, metric_col: str) -> pd.Series:
    if 'rating' not in metric_col.casefold():
        return pd.to_numeric(series, errors='coerce').dropna()
    numeric = pd.to_numeric(series, errors='coerce')
    return numeric.where(numeric.between(1, 5)).dropna()


def _format_correlation(value: float, diagonal: bool = False) -> str:
    """Format Pearson values for Heatmap labels, hover, and takeaways."""
    if pd.isna(value):
        return 'N/A'
    if diagonal:
        return '1'

    rounded = round(float(value), 3)
    if rounded == 0:
        return '0'
    formatted = f'{abs(rounded):.3f}'.rstrip('0').rstrip('.')
    return f'-{formatted}' if rounded < 0 else formatted


def _pearson_heatmap_matrix(df: pd.DataFrame, num_cols: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Build one consistently validated Pearson matrix for EDA and Visualizations."""
    preferred_columns = []
    for preferred_name in ('rating', 'reviews', 'price'):
        matched = next((c for c in df.columns if preferred_name in c.casefold()), '')
        if matched:
            preferred_columns.append(matched)

    if len(preferred_columns) < 2:
        fallback_cols = num_cols or _numeric_analysis_columns(df)
        preferred_columns = [c for c in fallback_cols if df[c].dropna().nunique() >= 2][:10]

    if len(preferred_columns) < 2:
        return pd.DataFrame(), []

    source = df[preferred_columns].copy()
    for col in preferred_columns:
        source[col] = pd.to_numeric(source[col], errors='coerce')
        if 'rating' in col.casefold():
            source[col] = source[col].where(source[col].between(1, 5))
        if 'reviews' in col.casefold():
            source[col] = source[col].where(source[col] >= 0)
        if 'price' in col.casefold():
            source[col] = source[col].where(source[col] >= 0)

    return source.corr(method='pearson'), preferred_columns


def _iqr_stats(series: pd.Series) -> dict[str, float | int]:
    values = pd.to_numeric(series, errors='coerce').dropna().astype(float)
    if values.empty:
        return {
            'count': 0,
            'q1': float('nan'),
            'median': float('nan'),
            'q3': float('nan'),
            'iqr': float('nan'),
            'lower': float('nan'),
            'upper': float('nan'),
            'outlier_count': 0,
            'outlier_pct': 0.0,
        }

    q1 = float(values.quantile(0.25))
    median = float(values.median())
    q3 = float(values.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_count = int(((values < lower) | (values > upper)).sum())
    return {
        'count': int(len(values)),
        'q1': q1,
        'median': median,
        'q3': q3,
        'iqr': iqr,
        'lower': lower,
        'upper': upper,
        'outlier_count': outlier_count,
        'outlier_pct': float(outlier_count / len(values) * 100.0),
    }


def _rating_reviews_app_pairs(
    df: pd.DataFrame,
    rating_col: str,
    reviews_col: str,
    app_col: str = '',
) -> pd.DataFrame:
    """Create one valid Rating-Reviews pair per unique application."""
    if not rating_col or not reviews_col or rating_col not in df.columns or reviews_col not in df.columns:
        return pd.DataFrame(columns=['Aplikasi', 'Reviews', 'Rating'])

    work = df[[c for c in (app_col, rating_col, reviews_col) if c and c in df.columns]].copy()
    work['_rating_valid'] = pd.to_numeric(work[rating_col], errors='coerce')
    work['_rating_valid'] = work['_rating_valid'].where(work['_rating_valid'].between(1, 5))
    work['_reviews_valid'] = pd.to_numeric(work[reviews_col], errors='coerce')
    work['_reviews_valid'] = work['_reviews_valid'].where(work['_reviews_valid'] >= 0)
    work = work.dropna(subset=['_rating_valid', '_reviews_valid'])

    if app_col and app_col in work.columns:
        work[app_col] = work[app_col].fillna('').astype(str).str.strip()
        work = work[
            work[app_col].ne('')
            & ~work[app_col].str.casefold().isin(['nan', 'none', 'null', 'tidak diketahui'])
        ]
        return (
            work.groupby(app_col, as_index=False)
            .agg(Reviews=('_reviews_valid', 'mean'), Rating=('_rating_valid', 'mean'))
            .rename(columns={app_col: 'Aplikasi'})
            .dropna(subset=['Aplikasi', 'Reviews', 'Rating'])
        )

    return pd.DataFrame({
        'Aplikasi': [f'Aplikasi {idx + 1}' for idx in range(len(work))],
        'Reviews': work['_reviews_valid'].astype(float).to_numpy(),
        'Rating': work['_rating_valid'].astype(float).to_numpy(),
    })


def _comparison_takeaway(groups: pd.Series, values: pd.Series, value_label: str) -> str:
    values = values.dropna()
    if values.empty:
        return 'Tidak ada nilai yang dapat dibandingkan pada data terpilih.'
    decimals = 4 if 'rating' in value_label.casefold() else 2
    highest_idx = values.idxmax()
    lowest_idx = values.idxmin()
    highest = float(values.loc[highest_idx])
    lowest = float(values.loc[lowest_idx])
    if highest == lowest:
        return f'Semua kelompok yang ditampilkan memiliki {value_label} yang sama, yaitu {format_number(highest)}.'
    ranked_values = values.sort_values(ascending=False)
    runner_up_idx = ranked_values.index[1]
    runner_up = float(values.loc[runner_up_idx])
    return (
        f'Di antara kelompok yang ditampilkan, {groups.loc[highest_idx]} memiliki {value_label} tertinggi '
        f'({format_number(highest, decimals)}); selisih dari posisi kedua ({groups.loc[runner_up_idx]}) '
        f'{format_number(highest - runner_up, decimals)}. Nilai terendah ada pada {groups.loc[lowest_idx]} '
        f'({format_number(lowest, decimals)}).'
    )


def _line_chart_takeaway(agg: pd.DataFrame, x_col: str, y_col: str, bucket_format: str) -> str:
    values = agg[y_col].dropna()
    if len(values) < 2:
        return 'Belum cukup titik data untuk membandingkan perubahan dari waktu ke waktu.'
    first = float(values.iloc[0])
    last = float(values.iloc[-1])
    direction = 'naik' if last > first else 'turun' if last < first else 'relatif stabil'
    change_pct = f' ({(last - first) / abs(first) * 100:+.1f}%)' if first else ''
    peak_idx = values.idxmax()
    peak_period = pd.Timestamp(agg.loc[peak_idx, x_col]).strftime(bucket_format)
    first_period = pd.Timestamp(agg.loc[values.index[0], x_col]).strftime(bucket_format)
    last_period = pd.Timestamp(agg.loc[values.index[-1], x_col]).strftime(bucket_format)
    return (
        f'Tren {direction}: {format_number(first)} pada {first_period} menjadi '
        f'{format_number(last)} pada {last_period}{change_pct}. '
        f'Nilai tertinggi {format_number(float(values.loc[peak_idx]))} terjadi pada {peak_period}.'
    )


def extract_filter_options(df: pd.DataFrame, config: AnalysisConfig | None) -> dict[str, Any]:
    """Build available dynamic filter choices strictly from columns existing in the dataset."""
    options: dict[str, Any] = {
        'has_date': False,
        'date_column': '',
        'min_date': '',
        'max_date': '',
        'has_category': False,
        'category_column': '',
        'categories': [],
        'has_region': False,
        'region_column': '',
        'regions': [],
        'extra_filters': [],
    }
    if not config or df.empty:
        return options

    if config.date_column and config.date_column in df.columns:
        dt_series = pd.to_datetime(df[config.date_column], errors='coerce').dropna()
        if len(dt_series) >= 1:
            options['has_date'] = True
            options['date_column'] = config.date_column
            options['min_date'] = dt_series.min().strftime('%Y-%m-%d')
            options['max_date'] = dt_series.max().strftime('%Y-%m-%d')

    if config.category_column and config.category_column in df.columns:
        cats = sorted(df[config.category_column].dropna().astype(str).unique().tolist())
        if cats:
            options['has_category'] = True
            options['category_column'] = config.category_column
            options['categories'] = cats[:100]

    if config.region_column and config.region_column in df.columns:
        regs = sorted(df[config.region_column].dropna().astype(str).unique().tolist())
        if regs:
            options['has_region'] = True
            options['region_column'] = config.region_column
            options['regions'] = regs[:100]

    for extra_col in (config.extra_filter_columns or []):
        if extra_col in df.columns and extra_col not in (config.category_column, config.region_column):
            vals = sorted(df[extra_col].dropna().astype(str).unique().tolist())
            if 1 <= len(vals) <= 50:
                options['extra_filters'].append({
                    'column': extra_col,
                    'param': f'extra_{extra_col}',
                    'values': vals,
                })

    return options


def apply_filters(
    df: pd.DataFrame,
    config: AnalysisConfig | None,
    query_params,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply active global GET filters to DataFrame and return filtered df + active state."""
    filtered = df.copy()
    active_filters: dict[str, Any] = {
        'start_date': (query_params.get('start_date') or '').strip(),
        'end_date': (query_params.get('end_date') or '').strip(),
        'category': (query_params.get('category') or '').strip(),
        'region': (query_params.get('region') or '').strip(),
        'extras': {},
        'is_filtered': False,
        'summary_parts': [],
    }

    if not config or filtered.empty:
        return filtered, active_filters

    if config.date_column and config.date_column in filtered.columns:
        dt_col = pd.to_datetime(filtered[config.date_column], errors='coerce')
        if active_filters['start_date']:
            start_dt = pd.to_datetime(active_filters['start_date'], errors='coerce')
            if pd.notna(start_dt):
                filtered = filtered[dt_col >= start_dt]
                dt_col = pd.to_datetime(filtered[config.date_column], errors='coerce')
                active_filters['is_filtered'] = True
                active_filters['summary_parts'].append(f"Mulai {active_filters['start_date']}")
        if active_filters['end_date']:
            end_dt = pd.to_datetime(active_filters['end_date'], errors='coerce')
            if pd.notna(end_dt):
                filtered = filtered[dt_col <= end_dt]
                active_filters['is_filtered'] = True
                active_filters['summary_parts'].append(f"Sampai {active_filters['end_date']}")

    if active_filters['category'] and config.category_column and config.category_column in filtered.columns:
        filtered = filtered[filtered[config.category_column].astype(str) == active_filters['category']]
        active_filters['is_filtered'] = True
        active_filters['summary_parts'].append(f"{config.category_column}: {active_filters['category']}")

    if active_filters['region'] and config.region_column and config.region_column in filtered.columns:
        filtered = filtered[filtered[config.region_column].astype(str) == active_filters['region']]
        active_filters['is_filtered'] = True
        active_filters['summary_parts'].append(f"{config.region_column}: {active_filters['region']}")

    for extra_col in (config.extra_filter_columns or []):
        param_name = f'extra_{extra_col}'
        val = (query_params.get(param_name) or '').strip()
        if val and extra_col in filtered.columns:
            filtered = filtered[filtered[extra_col].astype(str) == val]
            active_filters['extras'][extra_col] = val
            active_filters['is_filtered'] = True
            active_filters['summary_parts'].append(f"{extra_col}: {val}")

    return filtered.reset_index(drop=True), active_filters


def compute_kpis(
    df: pd.DataFrame,
    config: AnalysisConfig | None,
    total_unfiltered_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Compute at least 4 dynamic KPI cards grounded strictly in actual dataset columns."""
    kpis: list[dict[str, Any]] = []
    record_count = int(len(df))
    total_base = total_unfiltered_rows if total_unfiltered_rows is not None else record_count

    metric_col = ''
    if config and config.primary_metric and config.primary_metric in df.columns:
        if pd.api.types.is_numeric_dtype(df[config.primary_metric]):
            metric_col = config.primary_metric
    if not metric_col:
        num_cols = _numeric_analysis_columns(df)
        metric_col = num_cols[0] if num_cols else ''

    date_col = config.date_column if (config and config.date_column in df.columns) else ''

    # Compute previous-period comparison when date_col and metric_col exist
    period_comparison = None
    growth_pct = None
    if date_col and record_count >= 2:
        temp = df.copy()
        temp['_dt'] = pd.to_datetime(temp[date_col], errors='coerce')
        temp = temp.dropna(subset=['_dt']).sort_values('_dt')
        if len(temp) >= 2:
            if 'rating' in metric_col.casefold():
                temp['_metric_valid'] = pd.to_numeric(temp[metric_col], errors='coerce')
                temp['_metric_valid'] = temp['_metric_valid'].where(temp['_metric_valid'].between(1, 5))
                temp = temp.dropna(subset=['_metric_valid'])
                if len(temp) >= 2:
                    span_days = (temp['_dt'].max() - temp['_dt'].min()).days
                    temp['_period'] = temp['_dt'].dt.to_period('M') if span_days > 90 else temp['_dt'].dt.floor('D')
                    period_means = temp.groupby('_period')['_metric_valid'].mean().dropna()
                    if len(period_means) >= 2:
                        prev_val = float(period_means.iloc[0])
                        curr_val = float(period_means.iloc[-1])
                    else:
                        prev_val = curr_val = 0.0
                else:
                    prev_val = curr_val = 0.0
            else:
                span_days = (temp['_dt'].max() - temp['_dt'].min()).days
                temp['_period'] = temp['_dt'].dt.to_period('M') if span_days > 90 else temp['_dt'].dt.floor('D')
                period_values = temp.groupby('_period')[metric_col].sum()
                if len(period_values) >= 2:
                    prev_val = float(period_values.iloc[0])
                    curr_val = float(period_values.iloc[-1])
                else:
                    prev_val = curr_val = 0.0
            if prev_val != 0:
                growth_pct = ((curr_val - prev_val) / abs(prev_val)) * 100.0
                direction = 'naik' if growth_pct >= 0 else 'turun'
                period_comparison = f'{growth_pct:+.1f}% ({direction} dari periode awal ke periode akhir)'

    if metric_col and df[metric_col].notna().any():
        series = _valid_rating_series(df[metric_col], metric_col) if 'rating' in metric_col.casefold() else df[metric_col].dropna().astype(float)
        agg_method = 'mean' if 'rating' in metric_col.casefold() else (config.aggregation_method if config else 'sum')
        if agg_method == 'mean':
            agg_val = float(series.mean())
            agg_title = f'Rata-rata {metric_col}'
        elif agg_method == 'count':
            agg_val = float(series.count())
            agg_title = f'Jumlah Nilai {metric_col}'
        else:
            agg_val = float(series.sum())
            agg_title = f'Total {metric_col}'

        kpis.append({
            'title': agg_title,
            'value': format_number(agg_val),
            'description': f'Agregasi utama pada kolom numerik "{metric_col}"',
            'comparison': period_comparison or 'Perbandingan periode tidak tersedia (butuh >= 2 periode tanggal)',
            'trend_positive': growth_pct >= 0 if growth_pct is not None else None,
            'icon': 'bi-bar-chart-line-fill',
        })

        share_pct = (record_count / max(total_base, 1)) * 100.0
        kpis.append({
            'title': 'Jumlah Record',
            'value': format_number(record_count, 0),
            'description': f'Menampilkan {share_pct:.1f}% dari total {format_number(total_base, 0)} baris dataset aktif',
            'comparison': f'{df.shape[1]} kolom variabel aktif',
            'trend_positive': None,
            'icon': 'bi-table',
        })

        kpis.append({
            'title': f'Rata-rata {metric_col}',
            'value': format_number(float(series.mean())),
            'description': f'Median: {format_number(float(series.median()))} | Std: {format_number(float(series.std(ddof=1)) if len(series) > 1 else 0)}',
            'comparison': f'Nilai non-kosong: {int(series.count()):,}',
            'trend_positive': None,
            'icon': 'bi-calculator',
        })

        kpis.append({
            'title': f'Nilai Tertinggi ({metric_col})',
            'value': format_number(float(series.max())),
            'description': f'Nilai Terendah: {format_number(float(series.min()))}',
            'comparison': f'Rentang (Max - Min): {format_number(float(series.max() - series.min()))}',
            'trend_positive': None,
            'icon': 'bi-arrow-up-right-circle',
        })

        kpis.append({
            'title': 'Pertumbuhan Periode',
            'value': f'{growth_pct:+.1f}%' if growth_pct is not None else 'N/A',
            'description': (
                f'Perbandingan paruh periode akhir vs awal berdasarkan "{date_col}"'
                if growth_pct is not None
                else 'Data belum mencukupi untuk menghitung pertumbuhan antarperiode'
            ),
            'comparison': 'Pertumbuhan positif' if (growth_pct is not None and growth_pct >= 0) else ('Penurunan periode' if growth_pct is not None else 'Tidak tersedia'),
            'trend_positive': growth_pct >= 0 if growth_pct is not None else None,
            'icon': 'bi-graph-up-arrow',
        })
    else:
        # Pure categorical/non-numeric dataset fallback (still 100% real data, zero fake metrics)
        total_cells = max(record_count * max(df.shape[1], 1), 1)
        completeness = (1.0 - (int(df.isna().sum().sum()) / total_cells)) * 100.0
        kpis.append({
            'title': 'Jumlah Record',
            'value': format_number(record_count, 0),
            'description': f'Total baris pada dataset aktif ({df.shape[1]} kolom)',
            'comparison': period_comparison or 'Dataset tidak memiliki kolom metrik numerik utama',
            'trend_positive': None,
            'icon': 'bi-table',
        })
        cat_col = config.category_column if (config and config.category_column in df.columns) else ''
        if cat_col and not df[cat_col].dropna().empty:
            vc = df[cat_col].dropna().astype(str).value_counts()
            kpis.append({
                'title': f'Kategori Unik ({cat_col})',
                'value': format_number(len(vc), 0),
                'description': f'Kategori terbanyak: {vc.index[0]} ({vc.iloc[0]:,} record)',
                'comparison': f'Proporsi teratas: {vc.iloc[0] / max(record_count, 1) * 100:.1f}%',
                'trend_positive': None,
                'icon': 'bi-tags',
            })
        else:
            kpis.append({
                'title': 'Jumlah Variabel / Kolom',
                'value': str(df.shape[1]),
                'description': 'Seluruh kolom bertipe kategorikal/teks',
                'comparison': 'Agregasi numerik tidak berlaku',
                'trend_positive': None,
                'icon': 'bi-columns-gap',
            })
        kpis.append({
            'title': 'Kelengkapan Data',
            'value': f'{completeness:.1f}%',
            'description': f'Total sel kosong: {int(df.isna().sum().sum()):,}',
            'comparison': f'Baris duplikat: {int(df.duplicated().sum()):,}',
            'trend_positive': completeness >= 95.0,
            'icon': 'bi-check2-circle',
        })
        kpis.append({
            'title': 'Pertumbuhan Record',
            'value': f'{growth_pct:+.1f}%' if growth_pct is not None else 'N/A',
            'description': (
                f'Berdasarkan kolom tanggal "{date_col}"'
                if growth_pct is not None
                else 'Kolom tanggal tidak tersedia atau periode tidak mencukupi'
            ),
            'comparison': 'Berbasis jumlah record aktual',
            'trend_positive': growth_pct >= 0 if growth_pct is not None else None,
            'icon': 'bi-graph-up-arrow',
        })

    return kpis


def _apply_layout(fig: go.Figure, title: str, x_title: str = '', y_title: str = '', height: int = 380) -> str:
    fig.update_layout(
        title={'text': title, 'font': {'size': 15, 'color': '#0F172A', 'family': 'Inter, system-ui, sans-serif'}},
        xaxis_title=x_title or None,
        yaxis_title=y_title or None,
        template='plotly_white',
        height=height,
        margin={'l': 48, 'r': 24, 't': 52, 'b': 48},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='#FFFFFF',
        font={'color': '#334155', 'size': 12},
        hoverlabel={'bgcolor': '#0F172A', 'font_color': '#FFFFFF'},
    )
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        config={'responsive': True, 'displaylogo': False, 'modeBarButtonsToRemove': ['lasso2d', 'select2d']},
    )


def build_visualizations(df: pd.DataFrame, config: AnalysisConfig | None) -> dict[str, Any]:
    """Build interactive Plotly visualizations strictly adapted to actual dataset columns."""
    charts: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []

    if df.empty:
        return {
            'charts': charts,
            'skipped': [{'type': 'Semua Grafik', 'reason': 'Tidak ada baris data yang sesuai dengan filter yang dipilih.'}],
        }

    num_cols = _numeric_analysis_columns(df)
    metric_col = config.primary_metric if (config and config.primary_metric in df.columns and pd.api.types.is_numeric_dtype(df[config.primary_metric])) else (num_cols[0] if num_cols else '')
    sec_metric_col = config.secondary_metric if (config and config.secondary_metric in df.columns and config.secondary_metric != metric_col and pd.api.types.is_numeric_dtype(df[config.secondary_metric])) else (num_cols[1] if len(num_cols) > 1 else '')
    date_col = config.date_column if (config and config.date_column in df.columns) else ''
    cat_col = config.category_column if (config and config.category_column in df.columns) else ''
    reg_col = config.region_column if (config and config.region_column in df.columns) else ''

    # 1. Line Chart (only if date column has >= 2 distinct dates)
    if date_col:
        dt_df = df.copy()
        dt_df['_dt'] = pd.to_datetime(dt_df[date_col], errors='coerce')
        dt_df = dt_df.dropna(subset=['_dt']).sort_values('_dt')
        if dt_df['_dt'].nunique() >= 2:
            span_days = (dt_df['_dt'].max() - dt_df['_dt'].min()).days
            if span_days > 90:
                dt_df['_bucket'] = dt_df['_dt'].dt.to_period('M').dt.to_timestamp()
                bucket_label = f'{date_col} (Bulanan)'
            else:
                dt_df['_bucket'] = dt_df['_dt'].dt.floor('D')
                bucket_label = date_col

            skip_line = False
            if metric_col and 'rating' in metric_col.casefold():
                dt_df['_rating_valid'] = pd.to_numeric(dt_df[metric_col], errors='coerce')
                dt_df['_rating_valid'] = dt_df['_rating_valid'].where(dt_df['_rating_valid'].between(1, 5))
                dt_df = dt_df.dropna(subset=['_rating_valid'])
                if dt_df['_dt'].nunique() < 2:
                    skipped.append({
                        'type': 'Line Chart',
                        'reason': 'Tidak ada minimal dua periode dengan nilai Rating valid 1–5 pada data terfilter.',
                    })
                    skip_line = True

            if not skip_line:
                if metric_col:
                    aggregation_method = _bar_aggregation_method(metric_col)
                    value_col = '_rating_valid' if 'rating' in metric_col.casefold() else metric_col
                    agg = dt_df.groupby('_bucket', as_index=False)[value_col].agg(aggregation_method)
                    if 'rating' in metric_col.casefold():
                        agg = agg.rename(columns={'_rating_valid': metric_col})
                    aggregation_label = 'Rata-rata' if aggregation_method == 'mean' else 'Total'
                    y_col = metric_col
                    y_axis_label = f'{aggregation_label} {metric_col}'
                else:
                    agg = dt_df.groupby('_bucket', as_index=False).size().rename(columns={'size': 'Jumlah Record'})
                    y_col = 'Jumlah Record'
                    aggregation_label = 'jumlah record'
                    y_axis_label = 'Jumlah Record'
                title = f'Tren {y_axis_label} Berdasarkan {bucket_label}'

                fig_line = px.line(
                    agg, x='_bucket', y=y_col, markers=True,
                    color_discrete_sequence=['#1D4ED8'],
                )
                fig_line.update_traces(
                    line={'width': 2.5},
                    marker={'size': 6},
                    hovertemplate=f'{date_col}: %{{x|%Y-%m-%d}}<br>{y_axis_label}: %{{y:,.2f}}<extra></extra>',
                )
                rating_range = _rating_y_axis_range(metric_col, dt_df[metric_col]) if metric_col else None
                if rating_range:
                    fig_line.update_yaxes(range=rating_range)
                charts.append({
                    'id': 'line_chart',
                    'type': 'Line Chart',
                    'title': title,
                    'subtitle': f'Menampilkan {y_axis_label} per {bucket_label}; sumbu X menunjukkan waktu dan sumbu Y menunjukkan nilai.',
                    'takeaway': _line_chart_takeaway(
                        agg,
                        '_bucket',
                        y_col,
                        '%Y-%m' if span_days > 120 else '%Y-%m-%d',
                    ),
                    'html': _apply_layout(fig_line, title, date_col, y_axis_label),
                })
        else:
            skipped.append({
                'type': 'Line Chart',
                'reason': f'Kolom tanggal "{date_col}" hanya memiliki kurang dari 2 tanggal unik pada data terfilter.',
            })
    else:
        skipped.append({
            'type': 'Line Chart',
            'reason': 'Dataset tidak memiliki kolom tanggal sehingga grafik tren waktu tidak ditampilkan.',
        })

    # 2. Bar Chart (Category / Region comparison)
    group_col = cat_col or reg_col
    if not group_col:
        for c in df.columns:
            if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c]):
                if 2 <= df[c].nunique(dropna=True) <= 30:
                    group_col = c
                    break

    if group_col:
        if metric_col:
            aggregation_method = _bar_aggregation_method(metric_col)
            y_bar = f'Rata-rata {metric_col}' if aggregation_method == 'mean' else f'Total {metric_col}'
            bar_source = df[[group_col, metric_col]].copy()
            if 'rating' in metric_col.casefold():
                bar_source['_rating_valid'] = pd.to_numeric(bar_source[metric_col], errors='coerce')
                bar_source['_rating_valid'] = bar_source['_rating_valid'].where(bar_source['_rating_valid'].between(1, 5))
                bar_source = bar_source.dropna(subset=['_rating_valid'])
                value_col = '_rating_valid'
            else:
                value_col = metric_col
            bar_df = (
                bar_source.groupby(group_col, dropna=False)[value_col]
                .agg(aggregation_method)
                .reset_index()
                .sort_values(value_col, ascending=False)
                .head(12)
                .rename(columns={value_col: y_bar})
            )
            bar_df[group_col] = bar_df[group_col].fillna('Tidak Diketahui').astype(str)
            title = f'Perbandingan {y_bar} per {group_col} (Top {len(bar_df)})'
            text_format = '.3f' if aggregation_method == 'mean' else '.2s'
        else:
            bar_df = (
                df[group_col].fillna('Tidak Diketahui').astype(str)
                .value_counts()
                .head(12)
                .reset_index()
            )
            bar_df.columns = [group_col, 'Jumlah Record']
            y_bar = 'Jumlah Record'
            title = f'Distribusi Jumlah Record per {group_col}'
            text_format = '.2s'

        fig_bar = px.bar(
            bar_df, x=group_col, y=y_bar,
            color_discrete_sequence=['#2563EB'],
            text_auto=text_format,
        )
        fig_bar.update_yaxes(rangemode='tozero')
        fig_bar.update_traces(
            marker_color=_bar_colors(bar_df[y_bar], '#2563EB'),
            hovertemplate=f'{group_col}: %{{x}}<br>{y_bar}: %{{y:,.2f}}<extra></extra>',
        )
        charts.append({
            'id': 'bar_chart',
            'type': 'Bar Chart',
            'title': title,
            'subtitle': f'Membandingkan {y_bar} antar {group_col}; nilai tertinggi disorot oranye.',
            'takeaway': _comparison_takeaway(bar_df[group_col], bar_df[y_bar], y_bar),
            'html': _apply_layout(fig_bar, title, group_col, y_bar),
        })
    else:
        skipped.append({
            'type': 'Bar Chart',
            'reason': 'Tidak tersedia kolom kategorikal/wilayah yang relevan untuk perbandingan kelompok.',
        })

    # Optional secondary region bar chart if both category and region exist
    if cat_col and reg_col and reg_col != group_col:
        if metric_col:
            aggregation_method = _bar_aggregation_method(metric_col)
            y_reg = f'Rata-rata {metric_col}' if aggregation_method == 'mean' else f'Total {metric_col}'
            reg_source = df[[reg_col, metric_col]].copy()
            if 'rating' in metric_col.casefold():
                reg_source['_rating_valid'] = pd.to_numeric(reg_source[metric_col], errors='coerce')
                reg_source['_rating_valid'] = reg_source['_rating_valid'].where(reg_source['_rating_valid'].between(1, 5))
                reg_source = reg_source.dropna(subset=['_rating_valid'])
                region_value_col = '_rating_valid'
            else:
                region_value_col = metric_col
            reg_df = (
                reg_source.groupby(reg_col, dropna=False)[region_value_col]
                .agg(aggregation_method)
                .reset_index()
                .sort_values(region_value_col, ascending=True)
                .tail(12)
                .rename(columns={region_value_col: y_reg})
            )
            reg_df[reg_col] = reg_df[reg_col].fillna('Tidak Diketahui').astype(str)
        else:
            reg_df = (
                df[reg_col].fillna('Tidak Diketahui').astype(str)
                .value_counts()
                .head(12)
                .reset_index()
            )
            reg_df.columns = [reg_col, 'Jumlah Record']
            reg_df = reg_df.sort_values('Jumlah Record', ascending=True)
            y_reg = 'Jumlah Record'

        fig_reg = px.bar(
            reg_df, x=y_reg, y=reg_col, orientation='h',
            color_discrete_sequence=['#0EA5E9'],
        )
        fig_reg.update_xaxes(rangemode='tozero')
        fig_reg.update_traces(marker_color=_bar_colors(reg_df[y_reg], '#0EA5E9'))
        title_reg = f'Perbandingan {y_reg} Berdasarkan Wilayah ({reg_col})'
        charts.append({
            'id': 'region_bar_chart',
            'type': 'Bar Chart Wilayah',
            'title': title_reg,
            'subtitle': f'Membandingkan {y_reg} antar {reg_col}; nilai tertinggi disorot oranye.',
            'takeaway': _comparison_takeaway(reg_df[reg_col], reg_df[y_reg], y_reg),
            'html': _apply_layout(fig_reg, title_reg, y_reg, reg_col),
        })

    # 3. Histogram (numeric distribution)
    if metric_col and df[metric_col].dropna().nunique() >= 2:
        hist_df = df[[metric_col]].dropna()
        fig_hist = px.histogram(
            hist_df, x=metric_col, nbins=min(30, max(8, int(np.sqrt(len(hist_df))))),
            color_discrete_sequence=['#1E40AF'],
        )
        mean_val = float(hist_df[metric_col].mean())
        median_val = float(hist_df[metric_col].median())
        fig_hist.add_vline(
            x=mean_val, line_dash='dash', line_color='#D97706',
            annotation_text=f'Rata-rata: {format_number(mean_val)}',
        )
        title_hist = f'Distribusi Frekuensi {metric_col}'
        charts.append({
            'id': 'histogram_chart',
            'type': 'Histogram',
            'title': title_hist,
            'subtitle': f'Sumbu X menunjukkan nilai {metric_col}; sumbu Y menunjukkan jumlah data per rentang. Garis putus-putus menandai rata-rata.',
            'takeaway': (
                f'Rata-rata {format_number(mean_val)} dan median {format_number(median_val)}. '
                'Jarak yang besar di antara keduanya dapat menandakan sebaran miring atau pengaruh nilai ekstrem.'
            ),
            'html': _apply_layout(fig_hist, title_hist, metric_col, 'Frekuensi'),
        })
    else:
        skipped.append({
            'type': 'Histogram',
            'reason': 'Dataset tidak memiliki kolom numerik dengan variasi nilai yang cukup untuk histogram.',
        })

    # 4. Boxplot (spread & outlier detection)
    if metric_col and df[metric_col].dropna().nunique() >= 2:
        box_source = df[[metric_col] + ([group_col] if group_col and group_col in df.columns else [])].copy()
        if 'rating' in metric_col.casefold():
            box_source['_rating_valid'] = pd.to_numeric(box_source[metric_col], errors='coerce')
            box_source['_rating_valid'] = box_source['_rating_valid'].where(box_source['_rating_valid'].between(1, 5))
            box_source = box_source.dropna(subset=['_rating_valid'])
            box_source['_metric_valid'] = box_source['_rating_valid']
            box_value_col = '_metric_valid'
        else:
            box_source['_metric_valid'] = pd.to_numeric(box_source[metric_col], errors='coerce')
            box_source = box_source.dropna(subset=['_metric_valid'])
            box_value_col = '_metric_valid'

        if box_source.empty or len(box_source) < 2:
            skipped.append({
                'type': 'Boxplot',
                'reason': 'Tidak ada minimal dua nilai numerik valid pada filter aktif untuk menghitung persebaran IQR.',
            })
        else:
            box_df = box_source[[box_value_col] + ([group_col] if group_col and group_col in box_source.columns else [])].copy()
            box_df = box_df.rename(columns={box_value_col: metric_col})
            if group_col and group_col in box_df.columns and df[group_col].nunique(dropna=True) <= 10:
                box_df[group_col] = box_df[group_col].fillna('Tidak Diketahui').astype(str)
                fig_box = px.box(
                    box_df, x=group_col, y=metric_col, color=group_col,
                    color_discrete_sequence=PALETTE,
                )
                fig_box.update_layout(showlegend=False)
                title_box = f'Persebaran & Outlier {metric_col} per {group_col}'
                x_box = group_col
            else:
                fig_box = px.box(
                    box_df, y=metric_col,
                    color_discrete_sequence=['#0D9488'],
                )
                title_box = f'Persebaran & Deteksi Outlier {metric_col}'
                x_box = ''

            stats = _iqr_stats(box_df[metric_col])
            if 'rating' in metric_col.casefold():
                whisker_lower = max(stats["q1"] - 1.5 * stats["iqr"], box_df[metric_col].min())
                whisker_upper = min(stats["q3"] + 1.5 * stats["iqr"], box_df[metric_col].max())
                box_takeaway = (
                    f'Q1 {format_number(stats["q1"])}, median {format_number(stats["median"])}, '
                    f'Q3 {format_number(stats["q3"])}, IQR {format_number(stats["iqr"])}, '
                    f'lower whisker {format_number(whisker_lower)}, upper whisker {format_number(whisker_upper)}. '
                    f'Batas IQR: {format_number(stats["lower"])} sampai {format_number(stats["upper"])}. '
                    f'Terdeteksi {int(stats["outlier_count"]):,} outlier '
                    f'({stats["outlier_pct"]:.1f}% dari {int(stats["count"]):,} Rating valid).'
                )
                concentration = '50% Rating tengah terkonsentrasi'
                concentration += (
                    f' pada rentang {format_number(stats["q1"])}–{format_number(stats["q3"])}.'
                    f' Median {format_number(stats["median"])} menunjukkan titik tengah distribusi.'
                )
                if int(stats["outlier_count"]) > 0:
                    concentration += (
                        f' Sebanyak {int(stats["outlier_count"]):,} nilai terletak di luar batas IQR, '
                        'sehingga perlu ditinjau sebagai variasi ekstrem dalam data, bukan bukti kualitas aplikasi.'
                    )
                else:
                    concentration += (
                        ' Tidak ada nilai yang terdeteksi di luar batas IQR pada filter aktif.'
                    )
                box_takeaway += ' ' + concentration
                if group_col and group_col in box_df.columns:
                    group_medians = box_df.groupby(group_col)[metric_col].median().dropna()
                    if not group_medians.empty:
                        highest_group = group_medians.idxmax()
                        lowest_group = group_medians.idxmin()
                        box_takeaway += (
                            f' Median tertinggi pada "{highest_group}" '
                            f'({format_number(float(group_medians.loc[highest_group]))}); '
                            f'median terendah pada "{lowest_group}" '
                            f'({format_number(float(group_medians.loc[lowest_group]))}).'
                        )
            else:
                box_takeaway = (
                    f'Q1 {format_number(stats["q1"])}, median {format_number(stats["median"])}, '
                    f'Q3 {format_number(stats["q3"])}, IQR {format_number(stats["iqr"])}, '
                    f'batas bawah {format_number(stats["lower"])}, batas atas {format_number(stats["upper"])}, '
                    f'dan {int(stats["outlier_count"]):,} outlier '
                    f'({stats["outlier_pct"]:.1f}% dari {int(stats["count"]):,} nilai valid).'
                )

            charts.append({
                'id': 'boxplot_chart',
                'type': 'Boxplot',
                'title': title_box,
                'subtitle': 'Garis di dalam kotak adalah median; kotak merangkum 50% data tengah. Titik di luar whisker menandai nilai ekstrem menurut IQR 1,5×.',
                'takeaway': box_takeaway,
                'html': _apply_layout(fig_box, title_box, x_box, metric_col),
            })
    else:
        skipped.append({
            'type': 'Boxplot',
            'reason': 'Tidak tersedia variabel numerik yang memadai untuk visualisasi Boxplot.',
        })

    # 5. Scatter Plot: Reviews (X) vs Rating (Y)
    rating_col = next((c for c in df.columns if 'rating' in c.casefold()), '')
    reviews_col = next((c for c in df.columns if 'reviews' in c.casefold()), '')
    app_col = next((c for c in df.columns if c.casefold() in ('app', 'app name', 'application', 'application name')), '')
    if not app_col:
        app_col = next((c for c in df.columns if 'app' in c.casefold()), '')

    if rating_col and reviews_col:
        plot_source = _rating_reviews_app_pairs(df, rating_col, reviews_col, app_col)

        if len(plot_source) >= 3:
            corr_val = float(plot_source['Rating'].corr(plot_source['Reviews']))
            corr_str = f'r = {corr_val:+.3f}' if pd.notna(corr_val) else 'r = N/A'
            plot_df = plot_source[['Reviews', 'Rating']].copy()
            hover_name = 'Aplikasi' if 'Aplikasi' in plot_source.columns else None
            if hover_name:
                plot_df['Aplikasi'] = plot_source['Aplikasi']

            fig_scatter = px.scatter(
                plot_df,
                x='Reviews',
                y='Rating',
                hover_name='Aplikasi' if hover_name else None,
                color_discrete_sequence=PALETTE,
            )
            fig_scatter.update_traces(
                mode='markers',
                marker={'size': 8, 'opacity': 0.55, 'color': '#0EA5E9'},
                hovertemplate=(
                    '%{hovertext}<br>Reviews: %{x:,.0f}<br>Rating: %{y:.2f}<extra></extra>'
                    if hover_name
                    else 'Reviews: %{x:,.0f}<br>Rating: %{y:.2f}<extra></extra>'
                ),
            )
            fig_scatter.update_layout(showlegend=False)
            fig_scatter.update_xaxes(title='Jumlah Reviews')
            fig_scatter.update_yaxes(title='Rating', range=[1, 5])
            if plot_source['Reviews'].nunique() >= 2:
                trend_x = plot_source['Reviews'].to_numpy(dtype=float)
                trend_y = plot_source['Rating'].to_numpy(dtype=float)
                slope, intercept = np.polyfit(trend_x, trend_y, 1)
                trend_x_sorted = np.sort(trend_x)
                trend_y_predicted = slope * trend_x_sorted + intercept
                fig_scatter.add_trace(go.Scatter(
                    x=trend_x_sorted,
                    y=trend_y_predicted,
                    mode='lines',
                    line={'color': '#F97316', 'width': 2.5},
                    name='Garis tren linear',
                    hovertemplate='Tren linear: y = %{y:.3f}<extra></extra>',
                ))
                fig_scatter.update_layout(showlegend=True)
            title_sc = f'Hubungan Rating dan Reviews ({corr_str})'
            if pd.notna(corr_val):
                strength = 'kuat' if abs(corr_val) >= 0.7 else 'sedang' if abs(corr_val) >= 0.4 else 'lemah' if abs(corr_val) >= 0.2 else 'sangat lemah/hampir tidak ada'
                direction = 'positif/searah' if corr_val > 0 else 'negatif/berlawanan arah' if corr_val < 0 else 'netral'
                scatter_takeaway = (
                    f'Korelasi Pearson linear {direction} dengan kekuatan {strength} '
                    f'(r = {corr_val:+.3f}) dari {len(plot_source):,} pasangan Rating-Reviews aplikasi. '
                    'Hasil menunjukkan keterkaitan statistik, bukan sebab-akibat.'
                )
            else:
                scatter_takeaway = 'Korelasi Pearson tidak dapat dihitung dari pasangan nilai yang tersedia.'
            charts.append({
                'id': 'scatter_chart',
                'type': 'Scatter Plot',
                'title': title_sc,
                'subtitle': f'Setiap titik mewakili satu aplikasi; sumbu X adalah Jumlah Reviews dan sumbu Y adalah Rating pada rentang 1–5.',
                'takeaway': scatter_takeaway,
                'html': _apply_layout(fig_scatter, title_sc, 'Jumlah Reviews', 'Rating'),
            })
        else:
            skipped.append({
                'type': 'Scatter Plot',
                'reason': 'Jumlah pasangan aplikasi dengan Rating 1–5 dan Reviews valid tidak mencukupi (< 3 titik).',
            })
    else:
        skipped.append({
            'type': 'Scatter Plot',
            'reason': 'Diperlukan kolom Rating dan Reviews yang tersedia untuk menampilkan Scatter Plot.',
        })

    # 6. Correlation Heatmap (Rating, Reviews, Price)
    corr_matrix, preferred_heatmap_cols = _pearson_heatmap_matrix(df, num_cols)

    if len(preferred_heatmap_cols) >= 2 and not corr_matrix.empty:
        display_matrix = corr_matrix.round(3)
        display_text = [
            [
                _format_correlation(float(value), diagonal=(row_index == col_index))
                if pd.notna(value)
                else 'N/A'
                for col_index, value in enumerate(row)
            ]
            for row_index, row in enumerate(corr_matrix.values)
        ]
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=display_matrix.values,
                x=corr_matrix.columns.tolist(),
                y=corr_matrix.index.tolist(),
                colorscale='RdBu',
                zmin=-1,
                zmax=1,
                text=display_text,
                texttemplate='%{text}',
                customdata=display_text,
                hovertemplate='%{x} vs %{y}<br>Korelasi Pearson: %{customdata}<extra></extra>',
            )
        )
        title_heat = 'Heatmap Korelasi Variabel Numerik'
        correlation_pairs = [
            (left, right, float(corr_matrix.loc[left, right]))
            for index, left in enumerate(corr_matrix.columns)
            for right in corr_matrix.columns[index + 1:]
            if pd.notna(corr_matrix.loc[left, right])
        ]
        if correlation_pairs:
            strongest_pair = max(correlation_pairs, key=lambda pair: abs(pair[2]))
            near_zero_pairs = [pair for pair in correlation_pairs if abs(pair[2]) < 0.2]
            if len(near_zero_pairs) == len(correlation_pairs):
                heatmap_takeaway = (
                    f'Seluruh pasangan memiliki hubungan linear sangat lemah atau mendekati nol; '
                    f'pasangan terkuat adalah {strongest_pair[0]}–{strongest_pair[1]} '
                    f'(r = {_format_correlation(strongest_pair[2])}). Nilai mendekati nol tidak membuktikan bahwa tidak ada hubungan '
                    'selain korelasi linear; hanya menunjukkan hubungan linear Pearson sangat lemah.'
                )
            else:
                heatmap_takeaway = (
                    f'Korelasi terkuat pada pasangan {strongest_pair[0]} dan {strongest_pair[1]} '
                    f'(r = {_format_correlation(strongest_pair[2])}). Pasangan dengan nilai mendekati nol menunjukkan '
                    'hubungan linear sangat lemah atau hampir tidak ada; korelasi tidak menggambarkan hubungan non-linear '
                    'dan tidak menunjukkan sebab-akibat.'
                )
        else:
            heatmap_takeaway = 'Belum ada pasangan variabel dengan korelasi yang dapat dihitung.'
        charts.append({
            'id': 'heatmap_chart',
            'type': 'Heatmap Korelasi',
            'title': title_heat,
            'subtitle': 'Warna menunjukkan arah dan kekuatan hubungan linear: nilai mendekati +1 searah, 0 lemah, dan -1 berlawanan arah.',
            'takeaway': heatmap_takeaway,
            'html': _apply_layout(fig_heat, title_heat, '', '', height=420),
        })
    else:
        skipped.append({
            'type': 'Heatmap',
            'reason': 'Diperlukan minimal 2 kolom numerik bervariasi untuk membuat Heatmap korelasi.',
        })

    return {'charts': charts, 'skipped': skipped}


def compute_eda(df: pd.DataFrame, dataset: Dataset) -> dict[str, Any]:
    """Compute comprehensive Exploratory Data Analysis metrics and Plotly distribution figures."""
    rows, cols = df.shape
    duplicate_count = int(df.duplicated().sum())
    missing_total = int(df.isna().sum().sum())
    total_cells = max(rows * cols, 1)
    completeness_pct = round((1.0 - missing_total / total_cells) * 100.0, 2)
    uniqueness_pct = round((1.0 - duplicate_count / max(rows, 1)) * 100.0, 2)
    quality_score = round(completeness_pct * 0.7 + uniqueness_pct * 0.3, 2)
    memory_kb = round(float(df.memory_usage(deep=True).sum()) / 1024.0, 2)

    column_details = []
    for col in df.columns:
        s = df[col]
        miss = int(s.isna().sum())
        miss_pct = round((miss / max(rows, 1)) * 100.0, 2)
        column_details.append({
            'name': col,
            'dtype': str(s.dtype),
            'non_null': int(s.notna().sum()),
            'missing_count': miss,
            'missing_pct': miss_pct,
            'unique_count': int(s.nunique(dropna=True)),
        })

    num_cols = _numeric_analysis_columns(df)
    descriptive_stats = []
    outlier_summary = []
    for col in num_cols:
        s = df[col].dropna().astype(float)
        if 'rating' in col.casefold():
            s = s.where(s.between(1, 5)).dropna()
        if len(s) == 0:
            continue
        q1 = float(s.quantile(0.25))
        median = float(s.quantile(0.50))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = int(((s < lower) | (s > upper)).sum()) if iqr > 0 else 0
        descriptive_stats.append({
            'column': col,
            'count': int(s.count()),
            'mean': round(float(s.mean()), 4),
            'std': round(float(s.std(ddof=1)) if len(s) > 1 else 0.0, 4),
            'min': round(float(s.min()), 4),
            'q25': round(q1, 4),
            'median': round(median, 4),
            'q75': round(q3, 4),
            'max': round(float(s.max()), 4),
            'skew': round(float(s.skew()) if len(s) > 2 else 0.0, 4),
        })
        outlier_summary.append({
            'column': col,
            'q1': round(q1, 2),
            'q3': round(q3, 2),
            'iqr': round(iqr, 2),
            'lower_bound': round(lower, 2),
            'upper_bound': round(upper, 2),
            'outlier_count': outliers,
            'outlier_pct': round((outliers / max(len(s), 1)) * 100.0, 2),
        })

    corr_headers: list[str] = []
    corr_rows: list[dict[str, Any]] = []
    corr_heatmap_html = ''
    valid_num_cols = [c for c in num_cols if df[c].dropna().nunique() >= 2][:10]
    corr_df, heatmap_cols = _pearson_heatmap_matrix(df, num_cols)
    if len(heatmap_cols) >= 2 and not corr_df.empty:
        corr_df_display = corr_df.round(3)
        corr_headers = corr_df_display.columns.tolist()
        for idx, row in corr_df.iterrows():
            corr_rows.append({
                'column': idx,
                'values': [round(float(v), 3) if pd.notna(v) else None for v in row.tolist()],
            })
        display_text = [
            [
                _format_correlation(float(value), diagonal=(row_index == col_index))
                if pd.notna(value)
                else 'N/A'
                for col_index, value in enumerate(row)
            ]
            for row_index, row in enumerate(corr_df.values)
        ]
        fig_corr = go.Figure(
            data=go.Heatmap(
                z=corr_df_display.values,
                x=corr_headers,
                y=corr_headers,
                colorscale='RdBu',
                zmin=-1,
                zmax=1,
                text=display_text,
                texttemplate='%{text}',
                customdata=display_text,
                hovertemplate='%{x} vs %{y}<br>Korelasi Pearson: %{customdata}<extra></extra>',
            )
        )
        corr_heatmap_html = _apply_layout(fig_corr, 'Matriks Korelasi Antar Variabel Numerik', '', '', height=390)

    # Numeric distribution plots (up to 3 key numeric columns)
    dist_charts = []
    eda_histogram_names = []
    for preferred_name in ('rating', 'reviews', 'price'):
        matched = next((c for c in df.columns if preferred_name in c.casefold()), '')
        if matched:
            eda_histogram_names.append(matched)

    for col in eda_histogram_names:
        values = pd.to_numeric(df[col], errors='coerce').dropna()
        x_title = col
        y_title = 'Count'
        if 'rating' in col.casefold():
            values = values.where(values.between(1, 5)).dropna()
            if values.empty:
                continue
            fig = px.histogram(
                values.to_frame(name=col),
                x=col,
                nbins=25,
                color_discrete_sequence=['#2563EB'],
                text_auto=True,
            )
            fig.update_xaxes(title='Rating', range=[1, 5])
            fig.update_yaxes(title='Count')
            title = 'Distribusi Rating'
            x_title = 'Rating'
        elif 'reviews' in col.casefold():
            values = values.where(values >= 0).dropna()
            if values.empty:
                continue
            max_reviews = float(values.max())
            bin_size = 10000
            end_edge = max(bin_size, float(np.ceil(max_reviews / bin_size) * bin_size))
            fig = px.histogram(
                values.to_frame(name=col),
                x=col,
                color_discrete_sequence=['#0EA5E9'],
                text_auto=False,
            )
            fig.update_traces(
                xbins={
                    'start': 0,
                    'end': end_edge,
                    'size': bin_size,
                },
                hovertemplate='Interval Reviews: sekitar %{x}<br>Count: %{y}<extra></extra>',
            )
            fig.update_xaxes(
                title='Reviews',
                range=[0, end_edge],
                tickmode='array',
                tickvals=[0, 50000, 100000, 150000, 200000, end_edge],
                ticktext=['0', '50K', '100K', '150K', '200K', f'{int(end_edge)}'],
                tickfont={'size': 11, 'color': '#475569'},
                title_font={'size': 12, 'color': '#334155'},
                automargin=True,
            )
            fig.update_yaxes(
                title='Count',
                tickformat=',d',
                tickfont={'size': 11, 'color': '#475569'},
                title_font={'size': 12, 'color': '#334155'},
                rangemode='tozero',
                automargin=True,
            )
            fig.add_annotation(
                text='Free ($0)',
                xref='paper',
                yref='paper',
                x=0,
                y=1.08,
                showarrow=False,
                font={'size': 11, 'color': '#475569'},
            )
            title = 'Distribusi Reviews'
            x_title = 'Reviews'
        else:
            values = values.where(values >= 0).dropna()
            if values.empty:
                continue
            max_price = float(values.max()) if not values.empty else 0.0
            end_edge = max(401.0, float(np.ceil(max_price) + 1))
            free_values = values.where(values == 0).dropna()
            paid_values = values.where(values > 0).dropna()
            fig = go.Figure()
            paid_bins = [
                (0.0, 2.0, 'Paid (>$0–$2)'),
                (2.0, 5.0, 'Paid (>$2–$5)'),
                (5.0, 10.0, 'Paid (>$5–$10)'),
                (10.0, end_edge, 'Paid (>$10)'),
            ]
            bin_counts = [
                ('Free ($0)', int(len(free_values))),
            ]
            for lower, upper, interval_label in paid_bins:
                if lower == 0:
                    bin_values = paid_values.where(paid_values > lower).where(paid_values <= upper).dropna()
                elif upper >= end_edge:
                    bin_values = paid_values.where(paid_values > lower).dropna()
                else:
                    bin_values = paid_values.where(paid_values > lower).where(paid_values <= upper).dropna()
                bin_counts.append((interval_label, int(len(bin_values))))

            fig.add_trace(go.Histogram(
                x=[0] * int(len(free_values)),
                y=None,
                name='Free ($0)',
                marker={'color': '#2563EB', 'line': {'color': '#1E40AF', 'width': 2.5}},
                xbins={'start': -1.0, 'end': 1.0, 'size': 2},
                opacity=1.0,
                texttemplate='%{y}',
                textfont={'size': 12, 'color': '#0F172A'},
                hovertemplate='Free ($0):<br>Count: %{y} aplikasi<extra></extra>',
            ))

            for lower, upper, interval_label in paid_bins:
                if lower == 0:
                    bin_values = paid_values.where(paid_values > lower).where(paid_values <= upper).dropna()
                elif upper >= end_edge:
                    bin_values = paid_values.where(paid_values > lower).dropna()
                else:
                    bin_values = paid_values.where(paid_values > lower).where(paid_values <= upper).dropna()
                if bin_values.empty:
                    continue
                fig.add_trace(go.Histogram(
                    x=bin_values,
                    name=interval_label,
                    marker={
                        'color': '#F97316',
                        'line': {'color': '#C2410C', 'width': 1.2},
                    },
                    xbins={'start': lower, 'end': upper, 'size': upper - lower},
                    opacity=0.95,
                    texttemplate='%{y}',
                    textfont={'size': 11, 'color': '#7C2D12'},
                    hovertemplate=f'{interval_label} USD<br>Count: %{{y}} aplikasi<extra></extra>',
                ))

            tick_values = [0, 2, 5, 10, end_edge]
            tick_text = [
                ' $0',
                '$2',
                '$5',
                '$10',
                f'>={int(max_price)}',
            ]
            fig.update_xaxes(
                title='Price (USD)',
                range=[0, end_edge],
                tickmode='array',
                tickvals=tick_values,
                ticktext=tick_text,
                tickfont={'size': 11, 'color': '#475569'},
                title_font={'size': 12, 'color': '#334155'},
                automargin=True,
                tickangle=0,
            )
            fig.update_yaxes(
                title='Count',
                tickformat=',d',
                tickfont={'size': 11, 'color': '#475569'},
                title_font={'size': 12, 'color': '#334155'},
                rangemode='tozero',
                automargin=True,
            )
            title = 'Distribusi Price'
            x_title = 'Price'

        fig.update_layout(
            barmode='overlay',
            bargap=0.04,
            bargroupgap=0.02,
            showlegend=True,
            legend={
                'orientation': 'h',
                'yanchor': 'bottom',
                'y': 1.02,
                'xanchor': 'right',
                'x': 1,
                'font': {'size': 11, 'color': '#475569'},
            },
            title={'text': title, 'font': {'size': 16, 'color': '#0F172A', 'family': 'Inter, system-ui, sans-serif'}},
            font={'size': 12, 'color': '#334155', 'family': 'Inter, system-ui, sans-serif'},
            margin=({'l': 72, 'r': 28, 't': 64, 'b': 58} if title == 'Distribusi Price' else {'l': 58, 'r': 24, 't': 64, 'b': 58}),
            height=360,
            template='plotly_white',
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='#FFFFFF',
            hoverlabel={'bgcolor': '#0F172A', 'font_color': '#FFFFFF'},
        )
        fig.update_xaxes(
            title={'text': x_title, 'font': {'size': 12, 'color': '#334155'}},
            tickfont={'size': 11, 'color': '#475569'},
            automargin=True,
        )
        fig.update_yaxes(
            title={'text': y_title, 'font': {'size': 12, 'color': '#334155'}},
            tickfont={'size': 11, 'color': '#475569'},
            automargin=True,
        )
        dist_charts.append({
            'column': col,
            'html': fig.to_html(
                full_html=False,
                include_plotlyjs=False,
                config={'responsive': True, 'displaylogo': False, 'modeBarButtonsToRemove': ['lasso2d', 'select2d']},
            ),
        })

    return {
        'dataset_info': {
            'name': dataset.name,
            'filename': dataset.original_filename,
            'source_mode': 'Cleaned CSV (Pandas)' if dataset.is_cleaned else 'Original CSV',
            'rows': rows,
            'cols': cols,
            'duplicate_count': duplicate_count,
            'missing_total': missing_total,
            'completeness_pct': completeness_pct,
            'uniqueness_pct': uniqueness_pct,
            'quality_score': quality_score,
            'memory_kb': memory_kb,
            'numeric_cols_count': len(num_cols),
        },
        'column_details': column_details,
        'descriptive_stats': descriptive_stats,
        'outlier_summary': outlier_summary,
        'corr_headers': corr_headers,
        'corr_rows': corr_rows,
        'corr_heatmap_html': corr_heatmap_html,
        'dist_charts': dist_charts,
    }
