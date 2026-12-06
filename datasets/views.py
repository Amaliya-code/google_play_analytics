from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.core.files.base import ContentFile
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from accounts.decorators import admin_required
from insights.services import ensure_business_understanding
from .forms import (
    AnalysisConfigForm,
    CleaningOptionsForm,
    DatasetReplaceForm,
    DatasetUploadForm,
)
from .models import Dataset, UploadHistory
from .services import (
    create_or_update_metadata_and_config,
    list_server_importable_csvs,
    load_dataset_dataframe,
    profile_dataframe,
    read_csv_safely,
    run_pandas_cleaning,
    validate_csv_upload,
)


def _save_uploaded_dataset(uploaded_file, name: str, description: str, user, activate: bool, action: str = 'upload') -> Dataset:
    raw_bytes = uploaded_file.read()
    df, encoding, delimiter = read_csv_safely(raw_bytes)

    clean_name = (name or '').strip() or Path(uploaded_file.name).stem
    dataset = Dataset(
        name=clean_name,
        description=(description or '').strip(),
        original_filename=Path(uploaded_file.name).name,
        file_size=len(raw_bytes),
        delimiter=delimiter,
        encoding=encoding,
        uploaded_by=user,
    )
    dataset.original_file.save(Path(uploaded_file.name).name, ContentFile(raw_bytes), save=True)
    create_or_update_metadata_and_config(dataset, df, is_cleaned=False)

    if activate or not Dataset.objects.filter(is_active=True).exists():
        dataset.activate()

    ensure_business_understanding(dataset, user=user)

    UploadHistory.objects.create(
        dataset=dataset,
        dataset_name=dataset.name,
        action=action,
        performed_by=user,
        details={
            'filename': dataset.original_filename,
            'rows': int(df.shape[0]),
            'cols': int(df.shape[1]),
            'encoding': encoding,
            'delimiter': delimiter,
        },
    )
    return dataset


@admin_required
def data_management_view(request):
    """Admin data management hub: upload, import, dataset list, upload history."""
    upload_form = DatasetUploadForm()
    datasets_qs = Dataset.objects.select_related('metadata', 'uploaded_by', 'analysis_config').all()
    importable_files = list_server_importable_csvs()
    history_entries = UploadHistory.objects.select_related('performed_by', 'dataset')[:25]

    return render(
        request,
        'datasets/management.html',
        {
            'upload_form': upload_form,
            'datasets': datasets_qs,
            'importable_files': importable_files,
            'history_entries': history_entries,
            'page_title': 'Manajemen Dataset (Admin)',
        },
    )


@admin_required
@require_POST
def preview_upload_ajax(request):
    """Validate and preview an uploaded CSV before saving it to the database."""
    uploaded_file = request.FILES.get('csv_file')
    ok, err = validate_csv_upload(uploaded_file)
    if not ok:
        return JsonResponse({'ok': False, 'error': err}, status=400)

    try:
        raw_bytes = uploaded_file.read()
        df, encoding, delimiter = read_csv_safely(raw_bytes)
        profile = profile_dataframe(df, max_preview=10)
        return JsonResponse({
            'ok': True,
            'filename': Path(uploaded_file.name).name,
            'encoding': encoding,
            'delimiter': repr(delimiter),
            'rows': profile['rows'],
            'cols': profile['cols'],
            'duplicate_count': profile['duplicate_count'],
            'missing_total': profile['missing_total'],
            'quality_score': profile['quality_score'],
            'columns_info': profile['columns_info'],
            'preview_rows': profile['preview_rows'],
        })
    except Exception as exc:
        return JsonResponse({'ok': False, 'error': f'Gagal membaca CSV: {exc}'}, status=400)


@admin_required
@require_POST
def upload_dataset_view(request):
    """Validate, store, profile, and optionally activate a newly uploaded CSV dataset."""
    form = DatasetUploadForm(request.POST, request.FILES)
    if not form.is_valid():
        messages.error(request, 'Form upload tidak valid. Pastikan file CSV telah dipilih.')
        return redirect('datasets:management')

    uploaded_file = form.cleaned_data['csv_file']
    ok, err = validate_csv_upload(uploaded_file)
    if not ok:
        messages.error(request, err)
        return redirect('datasets:management')

    try:
        dataset = _save_uploaded_dataset(
            uploaded_file=uploaded_file,
            name=form.cleaned_data['name'],
            description=form.cleaned_data['description'],
            user=request.user,
            activate=form.cleaned_data['activate_immediately'],
            action='upload',
        )
        messages.success(
            request,
            f'Dataset "{dataset.name}" berhasil diunggah ({dataset.metadata.raw_rows} baris, {dataset.metadata.raw_cols} kolom). Silakan tinjau atau jalankan Data Cleaning.',
        )
        return redirect('datasets:cleaning', pk=dataset.pk)
    except Exception as exc:
        messages.error(request, f'Gagal memproses file CSV: {exc}')
        return redirect('datasets:management')


@admin_required
@require_POST
def import_dataset_view(request):
    """Import an existing CSV from server import directory safely."""
    filename = request.POST.get('filename', '').strip()
    if not filename or '/' in filename or '\\' in filename or '..' in filename:
        messages.error(request, 'Nama file impor tidak valid.')
        return redirect('datasets:management')

    import_dir = (Path(settings.MEDIA_ROOT) / 'datasets' / 'import').resolve()
    target_path = (import_dir / filename).resolve()
    if target_path.parent != import_dir or not target_path.exists() or target_path.suffix.lower() != '.csv':
        messages.error(request, 'File CSV yang dipilih tidak ditemukan di direktori impor server.')
        return redirect('datasets:management')

    try:
        raw_bytes = target_path.read_bytes()
        if len(raw_bytes) == 0 or b'\x00' in raw_bytes[:8192]:
            messages.error(request, 'File impor kosong atau bukan CSV valid.')
            return redirect('datasets:management')

        df, encoding, delimiter = read_csv_safely(raw_bytes)
        dataset = Dataset(
            name=target_path.stem,
            description=f'Diimpor dari direktori server: {filename}',
            original_filename=filename,
            file_size=len(raw_bytes),
            delimiter=delimiter,
            encoding=encoding,
            uploaded_by=request.user,
        )
        dataset.original_file.save(filename, ContentFile(raw_bytes), save=True)
        create_or_update_metadata_and_config(dataset, df, is_cleaned=False)
        dataset.activate()
        ensure_business_understanding(dataset, user=request.user)

        UploadHistory.objects.create(
            dataset=dataset,
            dataset_name=dataset.name,
            action='import',
            performed_by=request.user,
            details={
                'filename': filename,
                'rows': int(df.shape[0]),
                'cols': int(df.shape[1]),
            },
        )
        messages.success(request, f'Dataset "{dataset.name}" berhasil diimpor dan diaktifkan.')
        return redirect('datasets:cleaning', pk=dataset.pk)
    except Exception as exc:
        messages.error(request, f'Gagal mengimpor dataset: {exc}')
        return redirect('datasets:management')


@admin_required
def cleaning_redirect_view(request):
    """Redirect to active dataset's cleaning page or management if none active."""
    active = Dataset.objects.filter(is_active=True).first() or Dataset.objects.first()
    if active:
        return redirect('datasets:cleaning', pk=active.pk)
    messages.info(request, 'Belum ada dataset yang diunggah. Unggah dataset CSV terlebih dahulu.')
    return redirect('datasets:management')


@admin_required
def cleaning_view(request, pk: int):
    """Preview raw vs cleaned data and execute Pandas data cleaning."""
    dataset = get_object_or_404(Dataset.objects.select_related('metadata'), pk=pk)

    if request.method == 'POST':
        form = CleaningOptionsForm(request.POST)
        if form.is_valid():
            try:
                report = run_pandas_cleaning(
                    dataset=dataset,
                    user=request.user,
                    duplicate_strategy=form.cleaned_data['duplicate_strategy'],
                    missing_numeric_strategy=form.cleaned_data['missing_numeric_strategy'],
                    missing_categorical_strategy=form.cleaned_data['missing_categorical_strategy'],
                    outlier_strategy=form.cleaned_data['outlier_strategy'],
                    convert_types=form.cleaned_data['convert_types'],
                    trim_whitespace=form.cleaned_data['trim_whitespace'],
                )
                ensure_business_understanding(dataset, user=request.user)
                messages.success(
                    request,
                    f'Pembersihan data Pandas selesai. Baris: {report.before_summary["rows"]} → {report.after_summary["rows"]}, Missing: {report.before_summary["missing"]} → {report.after_summary["missing"]}.',
                )
                return redirect('datasets:cleaning', pk=dataset.pk)
            except Exception as exc:
                messages.error(request, f'Terjadi kesalahan saat cleaning data: {exc}')
    else:
        form = CleaningOptionsForm()

    latest_report = dataset.cleaning_reports.first()
    raw_df = load_dataset_dataframe(dataset, prefer_cleaned=False)
    raw_profile = profile_dataframe(raw_df, max_preview=10)
    working_df = load_dataset_dataframe(dataset, prefer_cleaned=True)
    working_profile = profile_dataframe(working_df, max_preview=10)

    return render(
        request,
        'datasets/cleaning.html',
        {
            'dataset': dataset,
            'form': form,
            'latest_report': latest_report,
            'reports': dataset.cleaning_reports.all()[:5],
            'raw_profile': raw_profile,
            'working_profile': working_profile,
            'page_title': f'Data Cleaning — {dataset.name}',
        },
    )


@admin_required
def dataset_structure_view(request, pk: int):
    """Display full column structure, dtypes, missing stats, and data preview."""
    dataset = get_object_or_404(Dataset.objects.select_related('metadata', 'analysis_config'), pk=pk)
    df = load_dataset_dataframe(dataset, prefer_cleaned=True)
    profile = profile_dataframe(df, max_preview=20)
    return render(
        request,
        'datasets/structure.html',
        {
            'dataset': dataset,
            'profile': profile,
            'page_title': f'Struktur Dataset — {dataset.name}',
        },
    )


@admin_required
def analysis_config_view(request, pk: int):
    """Allow Admin to customize column roles and KPI aggregation method."""
    dataset = get_object_or_404(Dataset.objects.select_related('metadata', 'analysis_config'), pk=pk)
    config = dataset.analysis_config
    df = load_dataset_dataframe(dataset, prefer_cleaned=True)
    profile = profile_dataframe(df, max_preview=5)

    all_cols = [c['name'] for c in profile['columns_info']]
    num_cols = [c['name'] for c in profile['columns_info'] if c['role'] == 'numeric']
    cat_cols = [c['name'] for c in profile['columns_info'] if c['role'] in ('category', 'region', 'text')]
    date_cols = [c['name'] for c in profile['columns_info'] if c['role'] == 'date']

    if request.method == 'POST':
        form = AnalysisConfigForm(
            request.POST,
            instance=config,
            column_choices=all_cols,
            numeric_choices=num_cols or all_cols,
            categorical_choices=cat_cols or all_cols,
            date_choices=date_cols or all_cols,
        )
        if form.is_valid():
            saved = form.save(commit=False)
            extra_selected = request.POST.getlist('extra_filter_columns')
            saved.extra_filter_columns = [
                c for c in extra_selected
                if c in all_cols and c not in (saved.category_column, saved.region_column)
            ][:4]
            saved.save()
            UploadHistory.objects.create(
                dataset=dataset,
                dataset_name=dataset.name,
                action='config',
                performed_by=request.user,
                details={
                    'date_column': saved.date_column,
                    'primary_metric': saved.primary_metric,
                    'category_column': saved.category_column,
                    'region_column': saved.region_column,
                },
            )
            messages.success(request, 'Konfigurasi analisis berhasil diperbarui.')
            return redirect('datasets:config', pk=dataset.pk)
    else:
        form = AnalysisConfigForm(
            instance=config,
            column_choices=all_cols,
            numeric_choices=num_cols or all_cols,
            categorical_choices=cat_cols or all_cols,
            date_choices=date_cols or all_cols,
        )

    return render(
        request,
        'datasets/config.html',
        {
            'dataset': dataset,
            'config': config,
            'form': form,
            'categorical_choices': cat_cols,
            'page_title': f'Konfigurasi Analisis — {dataset.name}',
        },
    )


@admin_required
@require_POST
def activate_dataset_view(request, pk: int):
    """Switch active dataset for the dashboard."""
    dataset = get_object_or_404(Dataset, pk=pk)
    dataset.activate()
    UploadHistory.objects.create(
        dataset=dataset,
        dataset_name=dataset.name,
        action='activate',
        performed_by=request.user,
        details={'dataset_id': dataset.pk},
    )
    messages.success(request, f'Dataset "{dataset.name}" kini aktif di Dashboard.')
    return redirect('datasets:management')


@admin_required
def replace_dataset_view(request, pk: int):
    """Replace an existing dataset's CSV file with a newer CSV version."""
    dataset = get_object_or_404(Dataset, pk=pk)
    if request.method == 'POST':
        form = DatasetReplaceForm(request.POST, request.FILES)
        if form.is_valid():
            uploaded_file = form.cleaned_data['csv_file']
            ok, err = validate_csv_upload(uploaded_file)
            if not ok:
                messages.error(request, err)
                return redirect('datasets:replace', pk=dataset.pk)

            try:
                raw_bytes = uploaded_file.read()
                df, encoding, delimiter = read_csv_safely(raw_bytes)
                if dataset.original_file:
                    dataset.original_file.delete(save=False)
                if dataset.cleaned_file:
                    dataset.cleaned_file.delete(save=False)

                dataset.original_filename = Path(uploaded_file.name).name
                dataset.file_size = len(raw_bytes)
                dataset.delimiter = delimiter
                dataset.encoding = encoding
                dataset.is_cleaned = False
                if form.cleaned_data['description']:
                    dataset.description = form.cleaned_data['description']
                dataset.original_file.save(Path(uploaded_file.name).name, ContentFile(raw_bytes), save=True)
                create_or_update_metadata_and_config(dataset, df, is_cleaned=False)
                ensure_business_understanding(dataset, user=request.user)

                UploadHistory.objects.create(
                    dataset=dataset,
                    dataset_name=dataset.name,
                    action='replace',
                    performed_by=request.user,
                    details={'new_filename': dataset.original_filename, 'rows': int(df.shape[0]), 'cols': int(df.shape[1])},
                )
                messages.success(request, f'Dataset "{dataset.name}" berhasil diganti dengan file terbaru.')
                return redirect('datasets:cleaning', pk=dataset.pk)
            except Exception as exc:
                messages.error(request, f'Gagal mengganti dataset: {exc}')
    else:
        form = DatasetReplaceForm()

    return render(
        request,
        'datasets/replace.html',
        {
            'dataset': dataset,
            'form': form,
            'page_title': f'Ganti Dataset — {dataset.name}',
        },
    )


@admin_required
@require_POST
def delete_dataset_view(request, pk: int):
    """Delete dataset record and stored raw/cleaned files from server."""
    dataset = get_object_or_404(Dataset, pk=pk)
    name = dataset.name
    was_active = dataset.is_active

    UploadHistory.objects.create(
        dataset=None,
        dataset_name=name,
        action='delete',
        performed_by=request.user,
        details={'deleted_id': dataset.pk, 'filename': dataset.original_filename},
    )

    if dataset.original_file:
        dataset.original_file.delete(save=False)
    if dataset.cleaned_file:
        dataset.cleaned_file.delete(save=False)
    dataset.delete()

    # If the active dataset was deleted, keep dashboard empty unless another exists?
    # Note: Let's NOT auto-activate another dataset silently unless admin chooses,
    # so deleting the only dataset returns dashboard cleanly to Empty State.
    if was_active:
        messages.info(request, f'Dataset aktif "{name}" telah dihapus. Dashboard kini berada pada kondisi kosong hingga dataset lain diaktifkan atau diunggah.')
    else:
        messages.success(request, f'Dataset "{name}" berhasil dihapus.')
    return redirect('datasets:management')
