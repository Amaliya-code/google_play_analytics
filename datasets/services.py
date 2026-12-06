import csv
import io
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from django.conf import settings
from django.core.files.base import ContentFile

from .models import (
    AnalysisConfig,
    CleaningReport,
    Dataset,
    DatasetMetadata,
    UploadHistory,
)


ALLOWED_EXTENSIONS = {'.csv'}

DATE_HINTS = ('date', 'tanggal', 'tgl', 'time', 'waktu', 'bulan', 'month', 'tahun', 'year', 'periode', 'period', 'created', 'order_date')
REGION_HINTS = ('region', 'wilayah', 'area', 'provinsi', 'province', 'kota', 'city', 'kabupaten', 'negara', 'country', 'lokasi', 'location', 'cabang', 'branch', 'zona', 'zone')
CATEGORY_HINTS = ('category', 'kategori', 'type', 'tipe', 'jenis', 'segment', 'segmen', 'group', 'kelompok', 'produk', 'product', 'dept', 'department', 'divisi', 'kelas', 'status', 'channel')
ID_HINTS = ('id', 'kode', 'code', 'no_', 'nomor', 'number', 'uuid', 'nik', 'nim', 'sku')


def validate_csv_upload(uploaded_file) -> tuple[bool, str]:
    """Validate extension, file size, and non-binary CSV structure."""
    if not uploaded_file:
        return False, 'Tidak ada file yang dipilih.'

    ext = Path(uploaded_file.name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        return False, f'Format file "{ext or "tidak diketahui"}" ditolak. Hanya file .csv yang diizinkan.'

    max_bytes = getattr(settings, 'MAX_CSV_UPLOAD_SIZE_MB', 50) * 1024 * 1024
    if uploaded_file.size == 0:
        return False, 'File CSV kosong (0 byte).'
    if uploaded_file.size > max_bytes:
        return False, f'Ukuran file melebihi batas maksimum {settings.MAX_CSV_UPLOAD_SIZE_MB} MB.'

    sample = uploaded_file.read(8192)
    uploaded_file.seek(0)
    if b'\x00' in sample:
        return False, 'File terdeteksi mengandung data biner dan bukan CSV teks yang valid.'

    return True, ''


def detect_encoding_and_delimiter(raw_bytes: bytes) -> tuple[str, str]:
    """Detect readable text encoding and CSV delimiter safely."""
    decoded = None
    chosen_encoding = 'utf-8'
    for enc in ('utf-8-sig', 'utf-8', 'cp1252', 'latin1'):
        try:
            decoded = raw_bytes[:16384].decode(enc)
            chosen_encoding = enc
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        decoded = raw_bytes[:16384].decode('latin1', errors='replace')
        chosen_encoding = 'latin1'

    delimiter = ','
    try:
        dialect = csv.Sniffer().sniff(decoded, delimiters=',;\t|')
        delimiter = dialect.delimiter
    except csv.Error:
        first_line = decoded.splitlines()[0] if decoded.splitlines() else ''
        counts = {d: first_line.count(d) for d in (',', ';', '\t', '|')}
        best = max(counts, key=counts.get)
        if counts[best] > 0:
            delimiter = best

    return chosen_encoding, delimiter


def read_csv_safely(file_path_or_bytes, encoding: str | None = None, delimiter: str | None = None) -> tuple[pd.DataFrame, str, str]:
    """Read CSV into a Pandas DataFrame with automatic encoding & delimiter handling."""
    if isinstance(file_path_or_bytes, (bytes, bytearray)):
        raw_bytes = bytes(file_path_or_bytes)
        if not encoding or not delimiter:
            det_enc, det_del = detect_encoding_and_delimiter(raw_bytes)
            encoding = encoding or det_enc
            delimiter = delimiter or det_del
        df = pd.read_csv(
            io.BytesIO(raw_bytes),
            encoding=encoding,
            sep=delimiter,
            low_memory=False,
        )
    else:
        with open(file_path_or_bytes, 'rb') as f:
            raw_bytes = f.read(16384)
        if not encoding or not delimiter:
            det_enc, det_del = detect_encoding_and_delimiter(raw_bytes)
            encoding = encoding or det_enc
            delimiter = delimiter or det_del
        df = pd.read_csv(
            file_path_or_bytes,
            encoding=encoding,
            sep=delimiter,
            low_memory=False,
        )

    # Clean whitespace from column headers
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty or len(df.columns) == 0:
        raise ValueError('Dataset CSV tidak memiliki baris data atau kolom yang valid.')
    return df, encoding, delimiter


def _try_parse_numeric_series(series: pd.Series) -> pd.Series | None:
    """Attempt converting formatted numeric strings (e.g. '1,250.50', 'Rp 50000') to numeric."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None
    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != '']
    if len(non_null) == 0:
        return None

    # Reject strings containing multiple letters (words/categories) unless currency prefixes
    cleaned = (
        non_null.str.replace(r'^(rp\.?|idr|\$|usd|eur)\s*', '', case=False, regex=True)
        .str.replace(r'[% ]', '', regex=True)
    )
    # Handle thousand separators safely: if comma used only as thousands (1,234,567) vs decimal (12,5)
    sample_vals = cleaned.head(50).tolist()
    looks_indonesian_thousands = any(re.match(r'^-?\d{1,3}(\.\d{3})+(,\d+)?$', v) for v in sample_vals)
    if looks_indonesian_thousands:
        cleaned = cleaned.str.replace('.', '', regex=False).str.replace(',', '.', regex=False)
    else:
        cleaned = cleaned.str.replace(',', '', regex=False)

    parsed = pd.to_numeric(cleaned, errors='coerce')
    valid_ratio = parsed.notna().sum() / len(non_null)
    if valid_ratio >= 0.85:
        full_str = series.astype(str).str.strip()
        full_cleaned = (
            full_str.str.replace(r'^(rp\.?|idr|\$|usd|eur)\s*', '', case=False, regex=True)
            .str.replace(r'[% ]', '', regex=True)
        )
        if looks_indonesian_thousands:
            full_cleaned = full_cleaned.str.replace('.', '', regex=False).str.replace(',', '.', regex=False)
        else:
            full_cleaned = full_cleaned.str.replace(',', '', regex=False)
        return pd.to_numeric(full_cleaned, errors='coerce')
    return None


def _try_parse_datetime_series(series: pd.Series, col_name: str) -> pd.Series | None:
    """Safely detect and convert date/datetime text columns without misparsing pure numbers."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None

    non_null = series.dropna().astype(str).str.strip()
    non_null = non_null[non_null != '']
    if len(non_null) == 0:
        return None

    col_lower = col_name.lower()
    has_date_hint = any(h in col_lower for h in DATE_HINTS)
    sample = non_null.head(30)
    has_date_separators = sample.str.contains(r'[-/]|^\d{4}\s|\b(?:jan|feb|mar|apr|mei|may|jun|jul|agu|aug|sep|okt|oct|nov|des|dec)\b', case=False, regex=True).mean()

    if not has_date_hint and has_date_separators < 0.6:
        return None
    if has_date_separators < 0.5:
        return None

    parsed = pd.to_datetime(series, errors='coerce', format='mixed')
    valid_ratio = parsed.notna().sum() / len(non_null)
    if valid_ratio >= 0.75:
        return parsed
    return None


def infer_column_role(series: pd.Series, col_name: str) -> str:
    """Classify a column into semantic role: date, numeric, region, category, id, or text."""
    lower = col_name.lower()
    if pd.api.types.is_datetime64_any_dtype(series):
        return 'date'
    if _try_parse_datetime_series(series, col_name) is not None:
        return 'date'

    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        if any(h == lower or lower.endswith(f'_{h}') or lower.startswith(f'{h}_') for h in ID_HINTS):
            return 'id'
        return 'numeric'

    nunique = int(series.nunique(dropna=True))
    total = max(int(len(series)), 1)
    if any(h in lower for h in REGION_HINTS) and nunique <= min(200, max(30, int(total * 0.6))):
        return 'region'
    if any(h in lower for h in CATEGORY_HINTS) and nunique <= min(100, max(25, int(total * 0.5))):
        return 'category'
    if nunique <= 30 and nunique >= 2:
        return 'category'
    if any(h in lower for h in ID_HINTS) and nunique > total * 0.7:
        return 'id'
    return 'text'


def profile_dataframe(df: pd.DataFrame, max_preview: int = 15) -> dict[str, Any]:
    """Compute structural metadata, missing/duplicate stats, quality score, and preview rows."""
    rows, cols = df.shape
    duplicate_count = int(df.duplicated().sum())
    missing_total = int(df.isna().sum().sum())
    total_cells = max(rows * cols, 1)
    completeness = 1.0 - (missing_total / total_cells)
    uniqueness = 1.0 - (duplicate_count / max(rows, 1))
    quality_score = round((completeness * 0.7 + uniqueness * 0.3) * 100.0, 2)

    columns_info = []
    for col in df.columns:
        s = df[col]
        miss = int(s.isna().sum())
        miss_pct = round((miss / max(rows, 1)) * 100.0, 2)
        role = infer_column_role(s, col)
        sample_vals = [str(v) for v in s.dropna().head(3).tolist()]
        columns_info.append({
            'name': col,
            'dtype': str(s.dtype),
            'role': role,
            'missing_count': miss,
            'missing_pct': miss_pct,
            'unique_count': int(s.nunique(dropna=True)),
            'sample_values': sample_vals,
        })

    preview_df = df.head(max_preview).copy()
    for col in preview_df.columns:
        if pd.api.types.is_datetime64_any_dtype(preview_df[col]):
            preview_df[col] = preview_df[col].dt.strftime('%Y-%m-%d %H:%M:%S').str.replace(' 00:00:00', '', regex=False)

    def _json_safe(val):
        if val is None or pd.isna(val):
            return None
        if isinstance(val, (np.integer,)):
            return int(val)
        if isinstance(val, (np.floating, float)):
            f = float(val)
            return None if (np.isnan(f) or np.isinf(f)) else f
        if isinstance(val, (np.bool_,)):
            return bool(val)
        return val

    preview_rows = [
        {str(k): _json_safe(v) for k, v in row.items()}
        for row in preview_df.to_dict(orient='records')
    ]

    return {
        'rows': int(rows),
        'cols': int(cols),
        'duplicate_count': duplicate_count,
        'missing_total': missing_total,
        'quality_score': quality_score,
        'columns_info': columns_info,
        'preview_rows': preview_rows,
    }


def detect_default_analysis_config(df: pd.DataFrame, columns_info: list[dict]) -> dict[str, Any]:
    """Select sensible default column mappings from the actual dataset schema."""
    date_col = ''
    category_col = ''
    region_col = ''
    numeric_cols = []
    categorical_candidates = []

    for info in columns_info:
        role = info['role']
        name = info['name']
        if role == 'date' and not date_col:
            date_col = name
        elif role == 'region' and not region_col:
            region_col = name
            categorical_candidates.append(name)
        elif role == 'category':
            if not category_col:
                category_col = name
            categorical_candidates.append(name)
        elif role == 'numeric':
            numeric_cols.append(name)

    # Prefer numeric column with higher variance / non-ID meaning for primary metric
    primary_metric = numeric_cols[0] if numeric_cols else ''
    secondary_metric = numeric_cols[1] if len(numeric_cols) > 1 else ''
    extra_filters = [c for c in categorical_candidates if c not in (category_col, region_col)][:3]

    return {
        'date_column': date_col,
        'primary_metric': primary_metric,
        'secondary_metric': secondary_metric,
        'category_column': category_col,
        'region_column': region_col,
        'extra_filter_columns': extra_filters,
    }


def create_or_update_metadata_and_config(dataset: Dataset, df: pd.DataFrame, is_cleaned: bool = False) -> DatasetMetadata:
    """Persist DatasetMetadata and initialize AnalysisConfig if missing."""
    profile = profile_dataframe(df)
    meta, created = DatasetMetadata.objects.get_or_create(dataset=dataset)
    if not is_cleaned or created:
        meta.raw_rows = profile['rows']
        meta.raw_cols = profile['cols']
        meta.duplicate_count = profile['duplicate_count']
        meta.missing_total = profile['missing_total']
    if is_cleaned:
        meta.cleaned_rows = profile['rows']
        meta.cleaned_cols = profile['cols']
        meta.cleaned_duplicate_count = profile['duplicate_count']
        meta.cleaned_missing_total = profile['missing_total']
    else:
        meta.cleaned_rows = profile['rows']
        meta.cleaned_cols = profile['cols']
        meta.cleaned_duplicate_count = profile['duplicate_count']
        meta.cleaned_missing_total = profile['missing_total']

    meta.quality_score = profile['quality_score']
    meta.columns_info = profile['columns_info']
    meta.preview_rows = profile['preview_rows']
    meta.save()

    defaults = detect_default_analysis_config(df, profile['columns_info'])
    config, cfg_created = AnalysisConfig.objects.get_or_create(
        dataset=dataset,
        defaults=defaults,
    )
    if not cfg_created and is_cleaned:
        # Refresh column validity if column names changed or were typed newly
        valid_cols = {c['name'] for c in profile['columns_info']}
        updated = False
        for field in ('date_column', 'primary_metric', 'secondary_metric', 'category_column', 'region_column'):
            val = getattr(config, field)
            if (val and val not in valid_cols) or (not val and defaults[field]):
                setattr(config, field, defaults[field])
                updated = True
        if updated:
            config.save()

    return meta


def run_pandas_cleaning(
    dataset: Dataset,
    user=None,
    duplicate_strategy: str = 'drop_first',
    missing_numeric_strategy: str = 'median',
    missing_categorical_strategy: str = 'mode',
    outlier_strategy: str = 'flag_only',
    convert_types: bool = True,
    trim_whitespace: bool = True,
) -> CleaningReport:
    """
    Execute transparent, non-destructive Pandas data cleaning on original_file
    and save the processed DataFrame separately into cleaned_file.
    """
    orig_path = dataset.get_original_file_path()
    if not orig_path:
        raise FileNotFoundError('File dataset asli tidak ditemukan di penyimpanan server.')

    df_raw, enc, delim = read_csv_safely(orig_path, dataset.encoding, dataset.delimiter)
    before_profile = profile_dataframe(df_raw)
    df = df_raw.copy()
    actions_taken: list[dict[str, str]] = []

    # 1. Data Validation: drop completely empty rows/columns
    empty_rows = int(df.isna().all(axis=1).sum())
    if empty_rows > 0:
        df = df.dropna(how='all').reset_index(drop=True)
        actions_taken.append({
            'step': 'Validasi Data',
            'detail': f'Menghapus {empty_rows} baris kosong total (seluruh kolom bernilai kosong).',
        })

    # Trim whitespace on string columns
    if trim_whitespace:
        trimmed_cols = 0
        for col in df.columns:
            if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
                non_na = df[col].notna()
                if non_na.any():
                    cleaned_col = df[col].where(~non_na, df[col].astype(str).str.strip())
                    cleaned_col = cleaned_col.replace({'': np.nan, 'nan': np.nan, 'None': np.nan, 'NULL': np.nan, 'null': np.nan})
                    df[col] = cleaned_col
                    trimmed_cols += 1
        if trimmed_cols > 0:
            actions_taken.append({
                'step': 'Standardisasi Teks',
                'detail': f'Membersihkan spasi berlebih dan string kosong ("", "NULL", "None") menjadi NaN pada {trimmed_cols} kolom teks.',
            })

    # 2. Data Type Conversion
    if convert_types:
        converted_dates = []
        converted_nums = []
        for col in df.columns:
            parsed_num = _try_parse_numeric_series(df[col])
            if parsed_num is not None:
                df[col] = parsed_num
                converted_nums.append(col)
                continue
            parsed_dt = _try_parse_datetime_series(df[col], col)
            if parsed_dt is not None:
                df[col] = parsed_dt
                converted_dates.append(col)
        if converted_nums:
            actions_taken.append({
                'step': 'Konversi Tipe Numerik',
                'detail': f'Mengonversi kolom teks berformat angka/mata uang ke tipe numerik: {", ".join(converted_nums)}.',
            })
        if converted_dates:
            actions_taken.append({
                'step': 'Konversi Tipe Tanggal',
                'detail': f'Mengonversi kolom tanggal ke format datetime standar: {", ".join(converted_dates)}.',
            })

    # 3. Duplicate Handling
    dup_count = int(df.duplicated().sum())
    if dup_count > 0:
        if duplicate_strategy == 'drop_first':
            df = df.drop_duplicates(keep='first').reset_index(drop=True)
            actions_taken.append({
                'step': 'Duplicate Handling',
                'detail': f'Mendeteksi {dup_count} baris duplikat identik dan menghapus duplikat dengan mempertahankan kemunculan pertama.',
            })
        else:
            actions_taken.append({
                'step': 'Duplicate Handling',
                'detail': f'Mendeteksi {dup_count} baris duplikat dan mempertahankannya sesuai konfigurasi.',
            })
    else:
        actions_taken.append({
            'step': 'Duplicate Handling',
            'detail': 'Tidak ditemukan baris duplikat identik pada dataset.',
        })

    # 4. Missing Value Detection & Treatment (adaptive, preserving data characteristics)
    missing_cols = {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().sum() > 0}
    if missing_cols:
        total_rows = max(len(df), 1)
        treated_notes = []
        for col, mcount in list(missing_cols.items()):
            pct = mcount / total_rows
            if pct > 0.6:
                # High missingness: avoid distorting distribution with arbitrary imputation unless zero_unknown
                if pd.api.types.is_numeric_dtype(df[col]):
                    treated_notes.append(f'{col} ({mcount} nilai / {pct*100:.1f}%): dipertahankan NaN karena proporsi missing > 60% agar tidak mendistorsi statistik')
                elif pd.api.types.is_datetime64_any_dtype(df[col]):
                    treated_notes.append(f'{col} ({mcount} nilai): dipertahankan NaT')
                else:
                    df[col] = df[col].fillna('Tidak Diketahui')
                    treated_notes.append(f'{col} ({mcount} nilai): diisi "Tidak Diketahui"')
                continue

            if pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
                if missing_numeric_strategy == 'median':
                    val = df[col].median()
                    if pd.notna(val):
                        df[col] = df[col].fillna(val)
                        treated_notes.append(f'{col} ({mcount} nilai): diisi median ({val:.2f})')
                elif missing_numeric_strategy == 'mean':
                    val = df[col].mean()
                    if pd.notna(val):
                        df[col] = df[col].fillna(val)
                        treated_notes.append(f'{col} ({mcount} nilai): diisi rata-rata ({val:.2f})')
                elif missing_numeric_strategy == 'zero':
                    df[col] = df[col].fillna(0)
                    treated_notes.append(f'{col} ({mcount} nilai): diisi 0')
                elif missing_numeric_strategy == 'drop_rows':
                    df = df.dropna(subset=[col]).reset_index(drop=True)
                    treated_notes.append(f'{col} ({mcount} nilai): baris dengan nilai kosong dihapus')
                else:
                    treated_notes.append(f'{col} ({mcount} nilai): dibiarkan apa adanya')
            elif pd.api.types.is_datetime64_any_dtype(df[col]):
                if missing_numeric_strategy == 'drop_rows':
                    df = df.dropna(subset=[col]).reset_index(drop=True)
                    treated_notes.append(f'{col} ({mcount} tanggal kosong): baris dihapus')
                else:
                    treated_notes.append(f'{col} ({mcount} tanggal kosong): dipertahankan NaT untuk integritas tren waktu')
            else:
                if missing_categorical_strategy == 'mode':
                    modes = df[col].mode(dropna=True)
                    fill_val = str(modes.iloc[0]) if len(modes) > 0 else 'Tidak Diketahui'
                    df[col] = df[col].fillna(fill_val)
                    treated_notes.append(f'{col} ({mcount} nilai): diisi modus ("{fill_val}")')
                elif missing_categorical_strategy == 'unknown':
                    df[col] = df[col].fillna('Tidak Diketahui')
                    treated_notes.append(f'{col} ({mcount} nilai): diisi "Tidak Diketahui"')
                elif missing_categorical_strategy == 'drop_rows':
                    df = df.dropna(subset=[col]).reset_index(drop=True)
                    treated_notes.append(f'{col} ({mcount} nilai): baris dihapus')
                else:
                    treated_notes.append(f'{col} ({mcount} nilai): dibiarkan apa adanya')

        actions_taken.append({
            'step': 'Missing Value Treatment',
            'detail': '; '.join(treated_notes),
        })
    else:
        actions_taken.append({
            'step': 'Missing Value Detection',
            'detail': 'Tidak ditemukan missing value pada dataset.',
        })

    # 5. Outlier Detection (IQR) & Adaptive Treatment
    outlier_notes = []
    numeric_cols = [
        c for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and not any(h == c.lower() or c.lower().endswith(f'_{h}') for h in ID_HINTS)
    ]
    for col in numeric_cols:
        s = df[col].dropna()
        if len(s) < 4:
            continue
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (df[col] < lower) | (df[col] > upper)
        ocount = int(mask.sum())
        if ocount > 0:
            if outlier_strategy == 'winsorize':
                df[col] = df[col].clip(lower=lower, upper=upper)
                outlier_notes.append(f'{col}: {ocount} outlier disesuaikan ke batas IQR [{lower:.2f}, {upper:.2f}] (Winsorize)')
            elif outlier_strategy == 'remove':
                df = df[~mask | df[col].isna()].reset_index(drop=True)
                outlier_notes.append(f'{col}: {ocount} baris outlier di luar [{lower:.2f}, {upper:.2f}] dihapus')
            else:
                outlier_notes.append(f'{col}: terdeteksi {ocount} outlier (batas IQR [{lower:.2f}, {upper:.2f}]); dipertahankan agar observasi ekstrem tetap tercatat')

    if outlier_notes:
        actions_taken.append({
            'step': 'Outlier Detection (IQR)',
            'detail': '; '.join(outlier_notes),
        })
    else:
        actions_taken.append({
            'step': 'Outlier Detection (IQR)',
            'detail': 'Tidak terdeteksi outlier signifikan berdasarkan metode IQR pada kolom numerik.',
        })

    # Format datetime columns cleanly to ISO string when persisting cleaned CSV
    df_to_save = df.copy()
    for col in df_to_save.columns:
        if pd.api.types.is_datetime64_any_dtype(df_to_save[col]):
            df_to_save[col] = df_to_save[col].dt.strftime('%Y-%m-%d %H:%M:%S').str.replace(' 00:00:00', '', regex=False)

    csv_buffer = io.StringIO()
    df_to_save.to_csv(csv_buffer, index=False, encoding='utf-8')
    cleaned_filename = f'cleaned_{dataset.pk}_{Path(dataset.original_filename).stem}.csv'
    if dataset.cleaned_file:
        dataset.cleaned_file.delete(save=False)
    dataset.cleaned_file.save(cleaned_filename, ContentFile(csv_buffer.getvalue().encode('utf-8')), save=False)
    dataset.is_cleaned = True
    dataset.save(update_fields=['cleaned_file', 'is_cleaned', 'updated_at'])

    create_or_update_metadata_and_config(dataset, df, is_cleaned=True)
    after_profile = profile_dataframe(df)

    report = CleaningReport.objects.create(
        dataset=dataset,
        before_summary={
            'rows': before_profile['rows'],
            'cols': before_profile['cols'],
            'duplicates': before_profile['duplicate_count'],
            'missing': before_profile['missing_total'],
            'quality_score': before_profile['quality_score'],
        },
        after_summary={
            'rows': after_profile['rows'],
            'cols': after_profile['cols'],
            'duplicates': after_profile['duplicate_count'],
            'missing': after_profile['missing_total'],
            'quality_score': after_profile['quality_score'],
        },
        actions_taken=actions_taken,
        config_used={
            'duplicate_strategy': duplicate_strategy,
            'missing_numeric_strategy': missing_numeric_strategy,
            'missing_categorical_strategy': missing_categorical_strategy,
            'outlier_strategy': outlier_strategy,
            'convert_types': convert_types,
            'trim_whitespace': trim_whitespace,
        },
        created_by=user,
    )

    UploadHistory.objects.create(
        dataset=dataset,
        dataset_name=dataset.name,
        action='clean',
        performed_by=user,
        details={
            'before_rows': before_profile['rows'],
            'after_rows': after_profile['rows'],
            'before_missing': before_profile['missing_total'],
            'after_missing': after_profile['missing_total'],
        },
    )
    return report


def load_dataset_dataframe(dataset: Dataset, prefer_cleaned: bool = True) -> pd.DataFrame:
    """Load the active dataset (cleaned if available) with proper parsed dtypes."""
    path = dataset.get_working_file_path() if prefer_cleaned else dataset.get_original_file_path()
    if not path:
        raise FileNotFoundError('File dataset tidak tersedia di server.')

    # Cleaned CSV is always saved UTF-8 comma-delimited
    if prefer_cleaned and dataset.is_cleaned and dataset.cleaned_file and path == dataset.cleaned_file.path:
        df, _, _ = read_csv_safely(path, encoding='utf-8', delimiter=',')
    else:
        df, _, _ = read_csv_safely(path, encoding=dataset.encoding, delimiter=dataset.delimiter)

    # Restore datetime dtypes based on config or heuristic
    config = getattr(dataset, 'analysis_config', None)
    date_col = config.date_column if config else ''
    for col in df.columns:
        if col == date_col or (not pd.api.types.is_numeric_dtype(df[col]) and _try_parse_datetime_series(df[col], col) is not None):
            parsed = pd.to_datetime(df[col], errors='coerce', format='mixed')
            if parsed.notna().sum() > 0:
                df[col] = parsed
    return df


def list_server_importable_csvs() -> list[dict[str, Any]]:
    """List CSV files placed inside MEDIA_ROOT/datasets/import/ for Admin import."""
    import_dir = Path(settings.MEDIA_ROOT) / 'datasets' / 'import'
    import_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for f in sorted(import_dir.glob('*.csv')):
        stat = f.stat()
        items.append({
            'filename': f.name,
            'size': stat.st_size,
            'size_display': f'{stat.st_size / 1024:.1f} KB' if stat.st_size >= 1024 else f'{stat.st_size} B',
        })
    return items
