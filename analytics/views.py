from django.shortcuts import render

from datasets.models import Dataset
from datasets.services import load_dataset_dataframe
from .services import (
    apply_filters,
    build_visualizations,
    compute_eda,
    compute_kpis,
    extract_filter_options,
)


def _load_active_filtered_context(request):
    dataset = Dataset.objects.filter(is_active=True).select_related('metadata', 'analysis_config').first()
    if not dataset:
        return None

    df = load_dataset_dataframe(dataset, prefer_cleaned=True)
    config = getattr(dataset, 'analysis_config', None)
    filter_options = extract_filter_options(df, config)
    filtered_df, active_filters = apply_filters(df, config, request.GET)
    return {
        'dataset': dataset,
        'config': config,
        'raw_df': df,
        'filtered_df': filtered_df,
        'filter_options': filter_options,
        'active_filters': active_filters,
    }


def visualizations_view(request):
    """Analytics & Visualization page (accessible by Viewer without login & Admin)."""
    ctx = _load_active_filtered_context(request)
    if not ctx:
        return render(request, 'analytics/visualizations.html', {'page_title': 'Analitik & Visualisasi'})

    viz = build_visualizations(ctx['filtered_df'], ctx['config'])
    kpis = compute_kpis(ctx['filtered_df'], ctx['config'], total_unfiltered_rows=len(ctx['raw_df']))

    return render(
        request,
        'analytics/visualizations.html',
        {
            'dataset': ctx['dataset'],
            'filter_options': ctx['filter_options'],
            'active_filters': ctx['active_filters'],
            'kpis': kpis,
            'charts': viz['charts'],
            'skipped_charts': viz['skipped'],
            'filtered_row_count': len(ctx['filtered_df']),
            'total_row_count': len(ctx['raw_df']),
            'page_title': 'Analitik & Visualisasi Data',
        },
    )


def eda_view(request):
    """Exploratory Data Analysis (EDA) page (accessible by Viewer & Admin)."""
    ctx = _load_active_filtered_context(request)
    if not ctx:
        return render(request, 'analytics/eda.html', {'page_title': 'Exploratory Data Analysis (EDA)'})

    eda = compute_eda(ctx['filtered_df'], ctx['dataset'])
    return render(
        request,
        'analytics/eda.html',
        {
            'dataset': ctx['dataset'],
            'filter_options': ctx['filter_options'],
            'active_filters': ctx['active_filters'],
            'eda': eda,
            'filtered_row_count': len(ctx['filtered_df']),
            'total_row_count': len(ctx['raw_df']),
            'page_title': 'Exploratory Data Analysis (EDA)',
        },
    )
