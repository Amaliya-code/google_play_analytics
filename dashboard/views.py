from django.shortcuts import render

from accounts.decorators import admin_required
from analytics.services import (
    apply_filters,
    build_visualizations,
    compute_kpis,
    extract_filter_options,
)
from datasets.models import Dataset, UploadHistory
from datasets.services import load_dataset_dataframe
from insights.services import ensure_business_understanding, generate_insights


def overview_view(request):
    """
    Main Dashboard Overview (accessible without login by Viewers & by Admin).
    Displays professional Empty State if no dataset has been uploaded/activated yet.
    """
    dataset = Dataset.objects.filter(is_active=True).select_related('metadata', 'analysis_config').first()
    if not dataset:
        return render(
            request,
            'dashboard/overview.html',
            {'page_title': 'Dashboard Overview'},
        )

    raw_df = load_dataset_dataframe(dataset, prefer_cleaned=True)
    config = getattr(dataset, 'analysis_config', None)
    filter_options = extract_filter_options(raw_df, config)
    filtered_df, active_filters = apply_filters(raw_df, config, request.GET)

    kpis = compute_kpis(filtered_df, config, total_unfiltered_rows=len(raw_df))
    viz = build_visualizations(filtered_df, config)
    findings = generate_insights(filtered_df, config)
    bu = ensure_business_understanding(dataset)

    return render(
        request,
        'dashboard/overview.html',
        {
            'dataset': dataset,
            'bu': bu,
            'filter_options': filter_options,
            'active_filters': active_filters,
            'kpis': kpis,
            'charts': viz['charts'][:4],
            'total_charts_count': len(viz['charts']),
            'skipped_charts': viz['skipped'],
            'findings': findings[:3],
            'filtered_row_count': len(filtered_df),
            'total_row_count': len(raw_df),
            'page_title': 'Dashboard Overview',
        },
    )


@admin_required
def admin_dashboard_view(request):
    """Protected Administrator Overview panel."""
    datasets_qs = Dataset.objects.select_related('metadata', 'analysis_config').all()
    active = datasets_qs.filter(is_active=True).first()
    recent_history = UploadHistory.objects.select_related('performed_by', 'dataset')[:10]

    return render(
        request,
        'dashboard/admin_dashboard.html',
        {
            'datasets_count': datasets_qs.count(),
            'cleaned_count': datasets_qs.filter(is_cleaned=True).count(),
            'active_dataset_obj': active,
            'recent_history': recent_history,
            'page_title': 'Dashboard Administrator',
        },
    )
