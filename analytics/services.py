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
    return (0, 20) if values.gt(5).any() else (0, 5)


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
        unique_dates = temp['_dt'].dt.to_period('M').unique() if temp['_dt'].nunique() > 31 else temp['_dt'].unique()
        if len(unique_dates) >= 2:
            if temp['_dt'].nunique() > 31:
                temp['_period'] = temp['_dt'].dt.to_period('M')
            else:
                temp['_period'] = temp['_dt']
            periods = sorted(temp['_period'].unique())
            mid = len(periods) // 2
            prev_periods = set(periods[:mid])
            curr_periods = set(periods[mid:])
            prev_df = temp[temp['_period'].isin(prev_periods)]
            curr_df = temp[temp['_period'].isin(curr_periods)]
            if metric_col:
                prev_val = float(prev_df[metric_col].sum())
                curr_val = float(curr_df[metric_col].sum())
            else:
                prev_val = float(len(prev_df))
                curr_val = float(len(curr_df))
            if prev_val != 0:
                growth_pct = ((curr_val - prev_val) / abs(prev_val)) * 100.0
                direction = 'naik' if growth_pct >= 0 else 'turun'
                period_comparison = f'{growth_pct:+.1f}% ({direction} dibanding paruh periode awal)'

    if metric_col and df[metric_col].notna().any():
        series = df[metric_col].dropna().astype(float)
        agg_method = config.aggregation_method if config else 'sum'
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
            if span_days > 120:
                dt_df['_bucket'] = dt_df['_dt'].dt.to_period('M').dt.to_timestamp()
                bucket_label = f'{date_col} (Bulanan)'
            else:
                dt_df['_bucket'] = dt_df['_dt'].dt.floor('D')
                bucket_label = date_col

            if metric_col:
                aggregation_method = _bar_aggregation_method(metric_col)
                agg = dt_df.groupby('_bucket', as_index=False)[metric_col].agg(aggregation_method)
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
            bar_df = (
                df.groupby(group_col, dropna=False)[metric_col]
                .agg(aggregation_method)
                .reset_index()
                .sort_values(metric_col, ascending=False)
                .head(12)
                .rename(columns={metric_col: y_bar})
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
            reg_df = (
                df.groupby(reg_col, dropna=False)[metric_col]
                .agg(aggregation_method)
                .reset_index()
                .sort_values(metric_col, ascending=True)
                .tail(12)
                .rename(columns={metric_col: y_reg})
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
        if group_col and df[group_col].nunique(dropna=True) <= 10:
            box_df = df[[group_col, metric_col]].dropna(subset=[metric_col]).copy()
            box_df[group_col] = box_df[group_col].fillna('Tidak Diketahui').astype(str)
            fig_box = px.box(
                box_df, x=group_col, y=metric_col, color=group_col,
                color_discrete_sequence=PALETTE,
            )
            fig_box.update_layout(showlegend=False)
            title_box = f'Persebaran & Outlier {metric_col} per {group_col}'
            x_box = group_col
        else:
            box_df = df[[metric_col]].dropna()
            fig_box = px.box(
                box_df, y=metric_col,
                color_discrete_sequence=['#0D9488'],
            )
            title_box = f'Persebaran & Deteksi Outlier {metric_col}'
            x_box = ''

        if group_col and group_col in box_df.columns and not box_df.empty:
            group_medians = box_df.groupby(group_col)[metric_col].median().dropna()
            if not group_medians.empty:
                highest_group = group_medians.idxmax()
                box_takeaway = (
                    f'Median {metric_col} tertinggi ada pada {highest_group} '
                    f'({format_number(float(group_medians.loc[highest_group]))}).'
                )
            else:
                box_takeaway = f'Tidak ada nilai {metric_col} yang dapat diringkas pada kelompok ini.'
        else:
            box_takeaway = f'Median {metric_col} adalah {format_number(float(box_df[metric_col].median()))}.'

        charts.append({
            'id': 'boxplot_chart',
            'type': 'Boxplot',
            'title': title_box,
            'subtitle': 'Garis di dalam kotak adalah median; kotak merangkum 50% data tengah. Titik di luar whisker menandai nilai ekstrem menurut IQR.',
            'takeaway': box_takeaway,
            'html': _apply_layout(fig_box, title_box, x_box, metric_col),
        })
    else:
        skipped.append({
            'type': 'Boxplot',
            'reason': 'Tidak tersedia variabel numerik yang memadai untuk visualisasi Boxplot.',
        })

    # 5. Scatter Plot (requires >= 2 numeric columns)
    if metric_col and sec_metric_col:
        sc_df = df[[metric_col, sec_metric_col]].dropna()
        if len(sc_df) >= 3:
            corr_val = sc_df[metric_col].corr(sc_df[sec_metric_col])
            corr_str = f'r = {corr_val:.3f}' if pd.notna(corr_val) else 'r = N/A'
            color_arg = None
            plot_df = df[[metric_col, sec_metric_col]].copy()
            if group_col and df[group_col].nunique(dropna=True) <= 8:
                plot_df[group_col] = df[group_col].fillna('Tidak Diketahui').astype(str)
                color_arg = group_col
            plot_df = plot_df.dropna(subset=[metric_col, sec_metric_col])

            fig_scatter = px.scatter(
                plot_df, x=metric_col, y=sec_metric_col, color=color_arg,
                color_discrete_sequence=PALETTE, opacity=0.8,
            )
            title_sc = f'Hubungan {metric_col} vs {sec_metric_col} ({corr_str})'
            if pd.notna(corr_val):
                strength = 'kuat' if abs(corr_val) >= 0.7 else 'sedang' if abs(corr_val) >= 0.3 else 'lemah'
                direction = 'positif' if corr_val > 0 else 'negatif' if corr_val < 0 else 'netral'
                scatter_takeaway = (
                    f'Korelasi linear {direction} {strength} (r = {corr_val:+.3f}). '
                    'Korelasi menunjukkan keterkaitan, bukan sebab-akibat.'
                )
            else:
                scatter_takeaway = 'Korelasi tidak dapat dihitung dari pasangan nilai yang tersedia.'
            charts.append({
                'id': 'scatter_chart',
                'type': 'Scatter Plot',
                'title': title_sc,
                'subtitle': f'Setiap titik mewakili satu record; sumbu X adalah {metric_col} dan sumbu Y adalah {sec_metric_col}.',
                'takeaway': scatter_takeaway,
                'html': _apply_layout(fig_scatter, title_sc, metric_col, sec_metric_col),
            })
        else:
            skipped.append({
                'type': 'Scatter Plot',
                'reason': 'Jumlah baris berpasangan tidak mencukupi (< 3 baris) untuk Scatter Plot.',
            })
    else:
        skipped.append({
            'type': 'Scatter Plot',
            'reason': 'Diperlukan minimal 2 kolom numerik berbeda untuk menampilkan Scatter Plot.',
        })

    # 6. Correlation Heatmap (requires >= 2 numeric columns)
    valid_num_cols = [c for c in num_cols if df[c].dropna().nunique() >= 2][:10]
    if len(valid_num_cols) >= 2:
        corr_matrix = df[valid_num_cols].corr().round(3)
        fig_heat = go.Figure(
            data=go.Heatmap(
                z=corr_matrix.values,
                x=corr_matrix.columns.tolist(),
                y=corr_matrix.index.tolist(),
                colorscale='RdBu',
                zmin=-1,
                zmax=1,
                text=corr_matrix.values.round(2),
                texttemplate='%{text}',
                hovertemplate='%{x} vs %{y}<br>Korelasi Pearson: %{z:.3f}<extra></extra>',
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
            heatmap_takeaway = (
                f'Korelasi terkuat pada pasangan {strongest_pair[0]} dan {strongest_pair[1]} '
                f'(r = {strongest_pair[2]:+.3f}). Korelasi menunjukkan keterkaitan, bukan sebab-akibat.'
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
    if len(valid_num_cols) >= 2:
        corr_df = df[valid_num_cols].corr().round(3)
        corr_headers = corr_df.columns.tolist()
        for idx, row in corr_df.iterrows():
            corr_rows.append({
                'column': idx,
                'values': [round(float(v), 3) if pd.notna(v) else None for v in row.tolist()],
            })
        fig_corr = go.Figure(
            data=go.Heatmap(
                z=corr_df.values,
                x=corr_headers,
                y=corr_headers,
                colorscale='RdBu',
                zmin=-1,
                zmax=1,
                text=corr_df.values.round(2),
                texttemplate='%{text}',
            )
        )
        corr_heatmap_html = _apply_layout(fig_corr, 'Matriks Korelasi Antar Variabel Numerik', '', '', height=390)

    # Numeric distribution plots (up to 3 key numeric columns)
    dist_charts = []
    for col in valid_num_cols[:3]:
        fig = px.histogram(df[[col]].dropna(), x=col, nbins=25, color_discrete_sequence=['#2563EB'])
        dist_charts.append({
            'column': col,
            'html': _apply_layout(fig, f'Distribusi {col}', col, 'Frekuensi', height=300),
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
