from pathlib import Path

from django.contrib import messages
from django.http import HttpResponse
from django.shortcuts import redirect, render

from accounts.decorators import admin_required
from analytics.services import apply_filters, extract_filter_options
from datasets.models import Dataset
from datasets.services import load_dataset_dataframe
from .services import dataframe_to_safe_csv_bytes, generate_analysis_pdf_bytes


@admin_required
def export_page_view(request):
    """Admin-only Export Report hub with filter preservation."""
    dataset = Dataset.objects.filter(is_active=True).select_related('metadata', 'analysis_config').first()
    if not dataset:
        return render(request, 'reports/export.html', {'page_title': 'Export Laporan (Admin)'})

    raw_df = load_dataset_dataframe(dataset, prefer_cleaned=True)
    config = getattr(dataset, 'analysis_config', None)
    filter_options = extract_filter_options(raw_df, config)
    filtered_df, active_filters = apply_filters(raw_df, config, request.GET)
    query_string = request.GET.urlencode()

    return render(
        request,
        'reports/export.html',
        {
            'dataset': dataset,
            'filter_options': filter_options,
            'active_filters': active_filters,
            'filtered_row_count': len(filtered_df),
            'total_row_count': len(raw_df),
            'query_string': query_string,
            'page_title': 'Export Laporan (Admin)',
        },
    )


@admin_required
def export_csv_view(request):
    """Export processed active dataset (full or filtered) as CSV."""
    dataset = Dataset.objects.filter(is_active=True).select_related('analysis_config').first()
    if not dataset:
        messages.warning(request, 'Tidak ada dataset aktif untuk diekspor.')
        return redirect('reports:export_page')

    raw_df = load_dataset_dataframe(dataset, prefer_cleaned=True)
    config = getattr(dataset, 'analysis_config', None)
    scope = request.GET.get('scope', 'filtered')
    if scope == 'full':
        export_df = raw_df
        suffix = 'full'
    else:
        export_df, active_filters = apply_filters(raw_df, config, request.GET)
        suffix = 'filtered' if active_filters['is_filtered'] else 'processed'

    csv_bytes = dataframe_to_safe_csv_bytes(export_df)
    stem = Path(dataset.original_filename).stem
    response = HttpResponse(csv_bytes, content_type='text/csv; charset=utf-8')
    response['Content-Disposition'] = f'attachment; filename="{stem}_{suffix}.csv"'
    return response


@admin_required
def export_pdf_view(request):
    """Export complete CRISP-DM Analytics Report PDF (full or filtered)."""
    dataset = Dataset.objects.filter(is_active=True).select_related('metadata', 'analysis_config').first()
    if not dataset:
        messages.warning(request, 'Tidak ada dataset aktif untuk dibuatkan laporan PDF.')
        return redirect('reports:export_page')

    raw_df = load_dataset_dataframe(dataset, prefer_cleaned=True)
    config = getattr(dataset, 'analysis_config', None)
    scope = request.GET.get('scope', 'filtered')
    if scope == 'full':
        target_df = raw_df
        active_filters = {'is_filtered': False, 'summary_parts': []}
    else:
        target_df, active_filters = apply_filters(raw_df, config, request.GET)

    pdf_bytes = generate_analysis_pdf_bytes(
        dataset=dataset,
        df=target_df,
        config=config,
        active_filters=active_filters,
        total_unfiltered_rows=len(raw_df),
    )
    stem = Path(dataset.original_filename).stem
    response = HttpResponse(pdf_bytes, content_type='application/pdf')
    response['Content-Disposition'] = f'attachment; filename="laporan_analitik_{stem}.pdf"'
    return response
