from typing import Any

import numpy as np
import pandas as pd

from analytics.services import (
    _numeric_analysis_columns,
    _rating_reviews_app_pairs,
    format_number,
)
from datasets.models import AnalysisConfig, Dataset
from datasets.services import load_dataset_dataframe
from .models import AnalyticalQuestion, BusinessUnderstanding


def _find_column(df: pd.DataFrame, hint: str) -> str:
    """Find a configured/data column by a case-insensitive name hint."""
    for column in df.columns:
        if hint in str(column).casefold():
            return str(column)
    return ''


def _is_rating_column(column: str) -> bool:
    return 'rating' in str(column).casefold()


def _valid_metric_series(series: pd.Series, column: str) -> pd.Series:
    """Coerce a metric to numeric and exclude invalid Rating values outside 1-5."""
    numeric = pd.to_numeric(series, errors='coerce')
    if _is_rating_column(column):
        numeric = numeric.where(numeric.between(1, 5))
    return numeric.dropna()


def _application_count(df: pd.DataFrame) -> int:
    app_column = _find_column(df, 'app')
    if app_column:
        return int(df[app_column].dropna().astype(str).nunique())
    name_column = _find_column(df, 'name')
    if name_column:
        return int(df[name_column].dropna().astype(str).nunique())
    return int(len(df))


def _category_aggregate(df: pd.DataFrame, group_column: str, metric_column: str) -> pd.Series:
    """Aggregate category values; Rating always uses valid-value MEAN."""
    if not metric_column or metric_column not in df.columns:
        return df[group_column].fillna('Tidak Diketahui').astype(str).value_counts()

    work = df[[group_column, metric_column]].copy()
    work['_metric'] = pd.to_numeric(work[metric_column], errors='coerce')
    if _is_rating_column(metric_column):
        work['_metric'] = work['_metric'].where(work['_metric'].between(1, 5))
        work = work.dropna(subset=['_metric'])
        if work.empty:
            return pd.Series(dtype=float)
        return work.groupby(group_column, dropna=False)['_metric'].mean().sort_values(ascending=False)

    work = work.dropna(subset=['_metric'])
    if work.empty:
        return pd.Series(dtype=float)
    return work.groupby(group_column, dropna=False)['_metric'].sum().sort_values(ascending=False)


def _rating_stats(series: pd.Series) -> dict[str, float | int]:
    """Compute IQR-based descriptive statistics using valid Rating values only."""
    values = pd.to_numeric(series, errors='coerce')
    values = values.where(values.between(1, 5)).dropna().astype(float)
    if values.empty:
        return {
            'count': 0, 'mean': float('nan'), 'median': float('nan'),
            'q1': float('nan'), 'q3': float('nan'), 'iqr': float('nan'),
            'lower': float('nan'), 'upper': float('nan'),
            'outlier_count': 0, 'outlier_pct': 0.0,
        }

    mean = float(values.mean())
    median = float(values.median())
    q1 = float(values.quantile(0.25))
    q3 = float(values.quantile(0.75))
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    outlier_mask = (values < lower) | (values > upper)
    outlier_count = int(outlier_mask.sum())
    return {
        'count': int(len(values)),
        'mean': mean,
        'median': median,
        'q1': q1,
        'q3': q3,
        'iqr': iqr,
        'lower': lower,
        'upper': upper,
        'outlier_count': outlier_count,
        'outlier_pct': float(outlier_count / len(values) * 100.0),
    }


def _correlation_description(value: float) -> tuple[str, str]:
    absolute = abs(value)
    if absolute >= 0.7:
        strength = 'kuat'
    elif absolute >= 0.4:
        strength = 'sedang'
    elif absolute >= 0.2:
        strength = 'lemah'
    else:
        strength = 'sangat lemah/hampir tidak ada'
    direction = 'positif/searah' if value > 0 else ('negatif/berlawanan arah' if value < 0 else 'netral')
    return strength, direction


def ensure_business_understanding(dataset: Dataset, user=None) -> BusinessUnderstanding:
    """Create dataset-specific Business Understanding & 3-5 grounded Analytical Questions."""
    bu, created = BusinessUnderstanding.objects.get_or_create(dataset=dataset)
    config = getattr(dataset, 'analysis_config', None)

    try:
        df = load_dataset_dataframe(dataset, prefer_cleaned=True)
    except Exception:
        df = pd.DataFrame()

    num_cols = _numeric_analysis_columns(df) if not df.empty else []
    metric_col = (
        config.primary_metric
        if (config and config.primary_metric in df.columns)
        else (num_cols[0] if num_cols else '')
    )
    sec_col = (
        config.secondary_metric
        if (config and config.secondary_metric in df.columns and config.secondary_metric != metric_col)
        else (num_cols[1] if len(num_cols) > 1 else '')
    )
    date_col = config.date_column if (config and config.date_column in df.columns) else ''
    cat_col = config.category_column if (config and config.category_column in df.columns) else ''
    reg_col = config.region_column if (config and config.region_column in df.columns) else ''

    if created or not bu.business_objective:
        cols_preview = ', '.join(list(df.columns[:6])) if not df.empty else 'kolom dataset'
        bu.background = (
            f'Dataset "{dataset.name}" ({dataset.original_filename}) terdiri dari {len(df):,} baris dan {df.shape[1] if not df.empty else 0} kolom '
            f'({cols_preview}). Analisis dilakukan menggunakan kerangka CRISP-DM untuk mengevaluasi pola aktual data secara objektif.'
        )
        bu.business_objective = (
            f'Mengevaluasi karakteristik, sebaran, dan kinerja utama pada dataset "{dataset.name}" '
            f'{"khususnya pada indikator " + metric_col if metric_col else "berdasarkan distribusi kategori dan frekuensi record"} '
            f'untuk mendukung pengambilan keputusan berbasis bukti data.'
        )
        bu.business_problem = (
            'Diperlukan pemetaan menyeluruh mengenai tren, perbedaan antar kelompok/wilayah, keterkaitan antarvariabel, '
            'serta deteksi anomali atau kualitas data agar pemangku kepentingan memperoleh gambaran kondisi aktual.'
        )
        bu.success_indicators = (
            '1) Seluruh KPI dan visualisasi terhitung dari data aktual tervalidasi; '
            '2) Setiap pertanyaan analitik terjawab secara kuantitatif atau dijelaskan keterbatasan datanya; '
            '3) Tersedia minimal 3 temuan dan rekomendasi operasional yang dapat ditindaklanjuti.'
        )
        if user and getattr(user, 'is_authenticated', False):
            bu.updated_by = user
        bu.save()

    if not df.empty:
        rating_col = metric_col if _is_rating_column(metric_col) else _find_column(df, 'rating')
        app_col = _find_column(df, 'app')
        category_col = cat_col or _find_column(df, 'category')

        if app_col and rating_col and category_col:
            questions_seed = [
                {
                    'question_text': f'Bagaimana perbedaan rata-rata {rating_col} aplikasi berdasarkan {category_col}, termasuk kategori tertinggi dan terendah?',
                    'analysis_type': 'category_top',
                    'target_columns': [category_col, rating_col, app_col],
                },
                {
                    'question_text': f'Bagaimana distribusi dan keberadaan outlier pada variabel {rating_col}?',
                    'analysis_type': 'anomaly',
                    'target_columns': [rating_col],
                },
                {
                    'question_text': f'Bagaimana jumlah record, aplikasi unik, duplikasi, dan sebarannya per kategori pada kolom {app_col}?',
                    'analysis_type': 'distribution',
                    'target_columns': [app_col, category_col],
                },
            ]

            existing = list(bu.questions.all())
            legacy_markers = (
                'Kelompok',
                'perbedaan rata-rata',
                'Bagaimana distribusi nilai serta keberadaan outlier',
                'Bagaimana distribusi dan keberadaan outlier',
                'Bagaimana distribusi dan variasi nilai pada kolom',
                'jumlah record, aplikasi unik',
                'Bagaimana perkembangan',
            )
            if not existing:
                for idx, item in enumerate(questions_seed, start=1):
                    AnalyticalQuestion.objects.create(
                        business_understanding=bu,
                        order=idx,
                        question_text=item['question_text'],
                        analysis_type=item['analysis_type'],
                        target_columns=item['target_columns'],
                        is_answerable=True,
                    )
            elif len(existing) == 3 and all(
                any(marker in (question.question_text or '') for marker in legacy_markers)
                for question in existing
            ):
                bu.questions.all().delete()
                for idx, item in enumerate(questions_seed, start=1):
                    AnalyticalQuestion.objects.create(
                        business_understanding=bu,
                        order=idx,
                        question_text=item['question_text'],
                        analysis_type=item['analysis_type'],
                        target_columns=item['target_columns'],
                        is_answerable=True,
                    )
        elif not bu.questions.exists():
            fallback_seed = []
            if cat_col and metric_col:
                fallback_seed.append({
                    'question_text': f'Kelompok {cat_col} mana yang menunjukkan {metric_col} tertinggi dan terendah?',
                    'analysis_type': 'category_top',
                    'target_columns': [cat_col, metric_col],
                })
            if date_col and metric_col:
                fallback_seed.append({
                    'question_text': f'Bagaimana perkembangan {metric_col} berdasarkan periode {date_col}?',
                    'analysis_type': 'trend',
                    'target_columns': [date_col, metric_col],
                })
            if metric_col:
                fallback_seed.append({
                    'question_text': f'Bagaimana distribusi nilai serta keberadaan outlier pada variabel {metric_col}?',
                    'analysis_type': 'anomaly',
                    'target_columns': [metric_col],
                })
            for idx, item in enumerate(fallback_seed[:5], start=1):
                AnalyticalQuestion.objects.create(
                    business_understanding=bu,
                    order=idx,
                    question_text=item['question_text'],
                    analysis_type=item['analysis_type'],
                    target_columns=item['target_columns'],
                    is_answerable=True,
                )

    return bu


def evaluate_analytical_questions(
    df: pd.DataFrame,
    bu: BusinessUnderstanding | None,
    config: AnalysisConfig | None,
) -> list[dict[str, Any]]:
    """Evaluate every Business Understanding analytical question against the filtered DataFrame."""
    if not bu:
        return []

    questions = list(bu.questions.all())
    if df.empty:
        return [
            {
                'id': q.pk,
                'order': q.order,
                'question_text': q.question_text,
                'analysis_type': q.get_analysis_type_display(),
                'target_columns': q.target_columns,
                'is_answerable': False,
                'answer_summary': 'Data hasil filter saat ini kosong (0 baris), sehingga analisis belum dapat dihitung.',
                'insight_text': 'Perluas rentang atau reset filter untuk melihat jawaban berbasis data.',
                'recommendation_text': 'Gunakan tombol Reset Filter untuk mengembalikan seluruh observasi dataset aktif.',
            }
            for q in questions
        ]

    num_cols = _numeric_analysis_columns(df)
    metric_col = (
        config.primary_metric
        if (config and config.primary_metric in df.columns and pd.api.types.is_numeric_dtype(df[config.primary_metric]))
        else (num_cols[0] if num_cols else '')
    )
    sec_col = (
        config.secondary_metric
        if (config and config.secondary_metric in df.columns and config.secondary_metric != metric_col and pd.api.types.is_numeric_dtype(df[config.secondary_metric]))
        else (num_cols[1] if len(num_cols) > 1 else '')
    )
    date_col = config.date_column if (config and config.date_column in df.columns) else ''
    cat_col = config.category_column if (config and config.category_column in df.columns) else ''
    reg_col = config.region_column if (config and config.region_column in df.columns) else ''

    results: list[dict[str, Any]] = []
    for q in questions:
        targets = [c for c in (q.target_columns or []) if c in df.columns]
        missing_targets = [c for c in (q.target_columns or []) if c not in df.columns]

        if missing_targets:
            results.append({
                'id': q.pk,
                'order': q.order,
                'question_text': q.question_text,
                'analysis_type': q.get_analysis_type_display(),
                'target_columns': q.target_columns,
                'is_answerable': False,
                'answer_summary': f'Keterbatasan data: kolom {", ".join(missing_targets)} tidak ditemukan pada dataset aktif.',
                'insight_text': 'Pertanyaan ini tidak dapat dijawab tanpa kolom pendukung pada dataset.',
                'recommendation_text': 'Sesuaikan pertanyaan analitik atau perbarui pemetaan kolom pada halaman Konfigurasi Analisis.',
            })
            continue

        atype = q.analysis_type
        answer = ''
        insight = ''
        rec = ''
        answerable = True

        if atype == 'trend':
            dcol = next((c for c in targets if pd.api.types.is_datetime64_any_dtype(df[c]) or c == date_col), date_col)
            mcol = next((c for c in targets if c != dcol and pd.api.types.is_numeric_dtype(df[c])), metric_col)
            if not dcol or dcol not in df.columns:
                answerable = False
                answer = 'Kolom tanggal tidak tersedia pada dataset untuk analisis tren waktu.'
                insight = 'Analisis kronologis memerlukan minimal satu kolom bertipe tanggal.'
                rec = 'Evaluasi distribusi lintas kategori sebagai alternatif pemantauan.'
            else:
                tmp = df.copy()
                tmp['_dt'] = pd.to_datetime(tmp[dcol], errors='coerce')
                tmp = tmp.dropna(subset=['_dt']).sort_values('_dt')
                if tmp['_dt'].nunique() < 2:
                    answerable = False
                    answer = f'Data pada rentang filter saat ini hanya mencakup {tmp["_dt"].nunique()} titik waktu.'
                    insight = 'Dibutuhkan minimal 2 titik waktu berbeda untuk melihat arah perubahan.'
                    rec = 'Perluas rentang tanggal filter untuk mengevaluasi tren.'
                else:
                    span = (tmp['_dt'].max() - tmp['_dt'].min()).days
                    tmp['_p'] = tmp['_dt'].dt.to_period('M') if span > 90 else tmp['_dt'].dt.floor('D')
                    if mcol and _is_rating_column(mcol):
                        tmp['_metric'] = pd.to_numeric(tmp[mcol], errors='coerce')
                        tmp['_metric'] = tmp['_metric'].where(tmp['_metric'].between(1, 5))
                        agg = tmp.groupby('_p')['_metric'].mean().dropna()
                    else:
                        agg = tmp.groupby('_p')[mcol].sum() if mcol else tmp.groupby('_p').size()
                    if len(agg) < 2:
                        answerable = False
                        answer = 'Tidak cukup nilai valid pada minimal dua periode untuk menghitung perubahan.'
                        insight = 'Tren belum dapat ditentukan karena periode terfilter tidak memiliki data Rating yang cukup.'
                        rec = 'Perluas filter periode atau kategori agar setiap periode memiliki data valid.'
                    else:
                        first_v = float(agg.iloc[0])
                        last_v = float(agg.iloc[-1])
                        pct = ((last_v - first_v) / abs(first_v) * 100.0) if first_v != 0 else 0.0
                        peak_p = str(agg.idxmax())
                        peak_v = float(agg.max())
                        direction = 'meningkat' if pct > 0 else ('menurun' if pct < 0 else 'stabil')
                        label_m = mcol or 'jumlah record'
                        answer = (
                            f'{label_m} {direction} sebesar {pct:+.1f}% dari periode awal ({format_number(first_v)}) '
                            f'ke periode akhir ({format_number(last_v)}). Puncak tertinggi terjadi pada {peak_p} ({format_number(peak_v)}).'
                        )
                        insight = f'Pola pergerakan menunjukkan kecenderungan {direction} sepanjang {len(agg)} periode pengamatan.'
                        rec = f'Tinjau periode puncak ({peak_p}) dan periode akhir untuk membandingkan kondisi data pada rentang filter aktif.'

        elif atype in ('category_top', 'category_compare'):
            gcol = next((c for c in targets if not pd.api.types.is_numeric_dtype(df[c])), cat_col if atype == 'category_top' else (reg_col or cat_col))
            mcol = next((c for c in targets if pd.api.types.is_numeric_dtype(df[c])), metric_col)
            if not gcol or gcol not in df.columns:
                answerable = False
                answer = 'Kolom kategori atau wilayah yang relevan tidak tersedia.'
                insight = 'Perbandingan kelompok memerlukan kolom kategorikal dengan minimal 2 kelompok.'
                rec = 'Pilih kolom kategori yang sesuai pada Konfigurasi Analisis.'
            else:
                if atype == 'category_compare':
                    grp = df[gcol].fillna('Tidak Diketahui').astype(str).value_counts()
                    label_m = 'jumlah aplikasi'
                elif mcol and mcol in df.columns:
                    grp = _category_aggregate(df, gcol, mcol)
                    label_m = mcol
                else:
                    grp = df[gcol].fillna('Tidak Diketahui').astype(str).value_counts()
                    label_m = 'jumlah record'
                if len(grp) < 1:
                    answerable = False
                    answer = 'Tidak ada nilai kelompok yang tersedia pada data terfilter.'
                else:
                    top_name = str(grp.index[0])
                    top_val = float(grp.iloc[0])
                    bot_name = str(grp.index[-1])
                    bot_val = float(grp.iloc[-1])
                    if _is_rating_column(label_m):
                        app_col = next((c for c in targets if 'app' in c.casefold()), '')
                        top_valid = df[[gcol, label_m] + ([app_col] if app_col else [])].copy()
                        top_valid['_rating_valid'] = pd.to_numeric(top_valid[label_m], errors='coerce')
                        top_valid['_rating_valid'] = top_valid['_rating_valid'].where(top_valid['_rating_valid'].between(1, 5))
                        top_valid = top_valid.dropna(subset=['_rating_valid'])
                        top_rows = top_valid[top_valid[gcol].astype(str) == top_name]
                        bot_rows = top_valid[top_valid[gcol].astype(str) == bot_name]
                        top_app_count = (
                            int(top_rows[app_col].dropna().astype(str).nunique())
                            if app_col else int(len(top_rows))
                        )
                        bot_app_count = (
                            int(bot_rows[app_col].dropna().astype(str).nunique())
                            if app_col else int(len(bot_rows))
                        )
                        answer = (
                            f'Kategori tertinggi: "{top_name}" dengan rata-rata {format_number(top_val)} '
                            f'({top_app_count:,} aplikasi valid). '
                            f'Kategori terendah: "{bot_name}" dengan rata-rata {format_number(bot_val)} '
                            f'({bot_app_count:,} aplikasi valid). '
                            f'Selisih rata-rata: {format_number(top_val - bot_val)}; '
                            f'dihitung dari {len(grp)} kategori pada filter aktif.'
                        )
                        insight = (
                            f'Pola perbandingan menunjukkan gap sebesar {format_number(top_val - bot_val)} poin '
                            f'pada rata-rata Rating; perbedaannya terpusat pada "{top_name}" dan "{bot_name}". '
                            'Ini adalah perbandingan deskriptif antar kategori, bukan bukti penyebab perbedaan.'
                        )
                        rec = (
                            f'Prioritaskan peninjauan distribusi Rating aplikasi pada kategori "{bot_name}" '
                            f'dan gunakan kategori "{top_name}" sebagai pembanding untuk menentukan apakah perlu evaluasi lanjutan.'
                        )
                    else:
                        total_val = float(grp.sum())
                        top_share = (top_val / total_val * 100.0) if total_val != 0 else 0.0
                        answer = (
                            f'Nilai {label_m} tertinggi dicapai oleh "{top_name}" sebesar {format_number(top_val)} '
                            f'({top_share:.1f}% dari total), sedangkan terendah adalah "{bot_name}" sebesar {format_number(bot_val)} '
                            f'dari {len(grp)} kelompok {gcol}.'
                        )
                        insight = f'Terdapat selisih {format_number(top_val - bot_val)} antara kelompok tertinggi dan terendah pada dimensi {gcol}.'
                        rec = f'Tinjau karakteristik "{top_name}" dan "{bot_name}" pada data terfilter untuk menentukan tindak lanjut yang relevan.'

        elif atype == 'correlation':
            num_targets = [c for c in targets if pd.api.types.is_numeric_dtype(df[c])]
            c1 = num_targets[0] if len(num_targets) >= 1 else metric_col
            c2 = num_targets[1] if len(num_targets) >= 2 else sec_col
            reviews_hint = next((c for c in num_targets if 'reviews' in c.casefold()), '')
            rating_hint = next((c for c in num_targets if _is_rating_column(c)), '')
            if reviews_hint and rating_hint:
                c1, c2 = rating_hint, reviews_hint
            category_hint = next((c for c in targets if c in (cat_col, reg_col) and c in df.columns), '')
            if category_hint and rating_hint and reviews_hint:
                work = df[[category_hint, rating_hint, reviews_hint]].copy()
                work['_rating'] = pd.to_numeric(work[rating_hint], errors='coerce')
                work['_rating'] = work['_rating'].where(work['_rating'].between(1, 5))
                work['_reviews'] = pd.to_numeric(work[reviews_hint], errors='coerce')
                work = work.dropna(subset=['_rating', '_reviews'])
                grouped = work.groupby(category_hint).agg(
                    rating_mean=('_rating', 'mean'),
                    reviews_total=('_reviews', 'sum'),
                ).dropna()
                if len(grouped) < 3 or grouped['rating_mean'].nunique() < 2 or grouped['reviews_total'].nunique() < 2:
                    answerable = False
                    answer = 'Belum cukup kategori dengan kombinasi Rating valid dan Reviews untuk menilai perbandingan.'
                    insight = 'Pertanyaan ini membutuhkan minimal tiga kategori yang bervariasi pada kedua indikator.'
                    rec = 'Perluas filter kategori atau periode agar tersedia data kategori yang memadai.'
                else:
                    r = float(grouped['rating_mean'].corr(grouped['reviews_total']))
                    abs_r = abs(r)
                    strength = 'kuat' if abs_r >= 0.7 else ('sedang' if abs_r >= 0.4 else ('lemah' if abs_r >= 0.2 else 'sangat lemah'))
                    direction = 'searah (positif)' if r >= 0 else 'berlawanan arah (negatif)'
                    top_reviews = str(grouped['reviews_total'].idxmax())
                    top_rating = str(grouped['rating_mean'].idxmax())
                    answer = (
                        f'Pada tingkat kategori {category_hint}, korelasi antara total {reviews_hint} '
                        f'dan rata-rata {rating_hint} adalah r = {r:.3f} (kekuatan {strength}, {direction}). '
                        f'Kategori dengan {reviews_hint} tertinggi adalah "{top_reviews}", sedangkan rata-rata {rating_hint} tertinggi pada "{top_rating}".'
                    )
                    insight = 'Hubungan ini bersifat statistik antar kategori dan tidak membuktikan bahwa jumlah Reviews menyebabkan Rating.'
                    rec = (
                        f'Tinjau aplikasi pada kategori "{top_rating}" untuk memahami praktik yang dapat dievaluasi pada kategori lain.'
                        if top_rating != top_reviews
                        else f'Mantau kategori "{top_rating}" dan bandingkan kualitas serta distribusi Ratingnya secara berkala.'
                    )
            elif not c1 or not c2 or c1 == c2:
                answerable = False
                answer = 'Diperlukan minimal 2 kolom numerik berbeda untuk menghitung korelasi.'
                insight = 'Dataset saat ini tidak mencukupi untuk analisis hubungan bivariat numerik.'
                rec = 'Tambahkan atau petakan metrik numerik sekunder jika tersedia.'
            else:
                pair = df[[c1, c2]].dropna()
                if _is_rating_column(c1):
                    pair = pair[pair[c1].apply(pd.to_numeric, errors='coerce').between(1, 5)]
                if _is_rating_column(c2):
                    pair = pair[pair[c2].apply(pd.to_numeric, errors='coerce').between(1, 5)]
                if len(pair) < 3 or pair[c1].nunique() < 2 or pair[c2].nunique() < 2:
                    answerable = False
                    answer = 'Jumlah observasi berpasangan yang bervariasi kurang dari 3 baris.'
                    insight = 'Korelasi tidak dapat dihitung secara reliabel pada variasi konstan atau sampel terlalu kecil.'
                    rec = 'Perluas cakupan filter data.'
                else:
                    r = float(pair[c1].corr(pair[c2]))
                    abs_r = abs(r)
                    strength = 'kuat' if abs_r >= 0.7 else ('sedang' if abs_r >= 0.4 else ('lemah' if abs_r >= 0.2 else 'sangat lemah'))
                    direction = 'searah (positif)' if r >= 0 else 'berlawanan arah (negatif)'
                    answer = f'Koefisien korelasi Pearson antara {c1} dan {c2} adalah r = {r:.3f} (keterkaitan {strength} dan {direction}, n = {len(pair):,}).'
                    insight = (
                        f'Variabel {c1} dan {c2} memiliki hubungan linear yang mendekati nol; hampir tidak ada hubungan linear.'
                        if abs_r < 0.2
                        else f'Variabel {c1} dan {c2} memiliki keterkaitan linear kategori {strength}; nilai r tidak membuktikan hubungan sebab-akibat.'
                    )
                    rec = f'Gunakan {c1} dan {c2} sebagai indikator pemantauan berpasangan dalam evaluasi performa.'

        else:  # distribution / anomaly
            app_distribution_col = next(
                (c for c in targets if 'app' in c.casefold() and c in df.columns),
                '',
            )
            if atype == 'distribution' and app_distribution_col:
                app_values = df[app_distribution_col].dropna().astype(str)
                total_records = int(len(df))
                unique_apps = int(app_values.nunique())
                frequencies = app_values.value_counts()
                duplicate_app_count = int(max(len(app_values) - unique_apps, 0))
                distinct_duplicated_names = int((frequencies > 1).sum())
                top_app = str(frequencies.index[0]) if len(frequencies) else '-'
                top_app_frequency = int(frequencies.iloc[0]) if len(frequencies) else 0

                app_category_col = next(
                    (c for c in targets if c in (cat_col, reg_col) and c in df.columns),
                    '',
                )
                if not app_category_col:
                    app_category_col = next(
                        (c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])
                         and c != app_distribution_col),
                        '',
                    )

                category_distribution = ''
                if app_category_col:
                    category_unique_apps = (
                        df[[app_category_col, app_distribution_col]]
                        .dropna()
                        .groupby(app_category_col)[app_distribution_col]
                        .nunique()
                        .sort_values(ascending=False)
                    )
                    if len(category_unique_apps):
                        top_category = str(category_unique_apps.index[0])
                        top_category_count = int(category_unique_apps.iloc[0])
                        bot_category = str(category_unique_apps.index[-1])
                        bot_category_count = int(category_unique_apps.iloc[-1])
                        category_distribution = (
                            f' Distribusi jumlah aplikasi unik berdasarkan {app_category_col}: '
                            f'{", ".join(f"{str(k)}={int(v)}" for k, v in category_unique_apps.items())}. '
                            f'Kategori terbanyak adalah "{top_category}" ({top_category_count:,} aplikasi unik), '
                            f'dan paling sedikit adalah "{bot_category}" ({bot_category_count:,} aplikasi unik).'
                        )

                answer = (
                    f'Kolom {app_distribution_col}: {total_records:,} total record aplikasi, '
                    f'{unique_apps:,} aplikasi unik, '
                    f'{duplicate_app_count:,} kemunculan berulang setelah kemunculan pertama, '
                    f'dan {distinct_duplicated_names:,} nama aplikasi yang memiliki kemunculan berulang.'
                )
                if top_app_frequency > 1:
                    answer += f' Aplikasi dengan kemunculan tertinggi adalah "{top_app}" ({top_app_frequency:,} record).'
                else:
                    answer += ' Tidak ditemukan nama aplikasi yang berulang.'
                answer += category_distribution

                duplicate_share = (duplicate_app_count / total_records * 100.0) if total_records else 0.0
                insight = (
                    f'Dari {total_records:,} record, {unique_apps:,} nama bersifat unik '
                    f'dan {duplicate_app_count:,} kemunculan ({duplicate_share:.1f}%) merupakan kemunculan tambahan '
                    f'lintas {distinct_duplicated_names:,} nama aplikasi yang berulang.'
                    + (f' Konsentrasi tertinggi terjadi pada "{top_app}", dengan {top_app_frequency:,} kemunculan.' if top_app_frequency > 1 else '')
                )
                rec = (
                    f'Validasi nama aplikasi dan kategorinya sebelum menghitung metrik per aplikasi; '
                    f'tetapkan aturan unik untuk aplikasi pada rentang filter aktif.'
                    if duplicate_app_count > 0
                    else 'Pertahankan pemantauan jumlah aplikasi unik dan distribusinya berdasarkan kategori.'
                )
            if not (atype == 'distribution' and app_distribution_col):
                tcol = next((c for c in targets if _is_rating_column(c) and c in df.columns), '')
                if not tcol:
                    tcol = next((c for c in targets if pd.api.types.is_numeric_dtype(df[c])), metric_col)
                if tcol and tcol in df.columns:
                    stats = _rating_stats(df[tcol]) if _is_rating_column(tcol) else None
                    s = _valid_metric_series(df[tcol], tcol)
                    if s.empty or len(s) < 2 or (stats and pd.isna(stats['mean'])):
                        answerable = False
                        answer = f'Tidak cukup nilai {tcol} yang valid pada rentang yang ditentukan.'
                        insight = 'Analisis distribusi belum dapat dilakukan.'
                        rec = 'Perluas atau reset filter sehingga tersedia minimal dua nilai Rating valid.'
                    elif stats:
                        answer = (
                            f'Mean Rating = {format_number(stats["mean"])}; median = {format_number(stats["median"])}; '
                            f'Q1 = {format_number(stats["q1"])}; Q3 = {format_number(stats["q3"])}; '
                            f'IQR = {format_number(stats["iqr"])}; batas bawah IQR = {format_number(stats["lower"])}; '
                            f'batas atas IQR = {format_number(stats["upper"])}. '
                            f'Batas atas IQR {format_number(stats["upper"])} adalah batas statistik untuk mendeteksi outlier, '
                            'bukan nilai Rating aktual atau rentang Rating sah 1–5. '
                            f'Ditemukan {int(stats["outlier_count"]):,} outlier '
                            f'({stats["outlier_pct"]:.1f}% dari {int(stats["count"]):,} Rating valid).'
                        )
                        insight = (
                            f'Mean dan median memiliki selisih {format_number(abs(stats["mean"] - stats["median"]))}; '
                            f'rentang tengah IQR adalah {format_number(stats["iqr"])}. '
                            f'{int(stats["outlier_count"]):,} nilai berada di luar batas statistik IQR, '
                            'bukan di luar rentang Rating yang sah 1–5.'
                            if int(stats["outlier_count"]) > 0
                            else f'Mean dan median memiliki selisih {format_number(abs(stats["mean"] - stats["median"]))}; '
                            'tidak ada nilai di luar batas statistik IQR pada filter aktif.'
                        )
                        rec = (
                            f'Tinjau aplikasi atau record yang berada di luar batas IQR untuk memeriksa validitas pencatatan '
                            'dan mendukung evaluasi lanjutan, tanpa mengubah atau menghapus data secara otomatis.'
                            if int(stats["outlier_count"]) > 0
                            else 'Gunakan mean, median, dan IQR sebagai baseline pemantauan; tidak perlu menandai outlier IQR saat ini.'
                        )
                    else:
                        q1 = float(s.quantile(0.25))
                        med = float(s.quantile(0.50))
                        q3 = float(s.quantile(0.75))
                        iqr = q3 - q1
                        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                        outliers = int(((s < lower) | (s > upper)).sum()) if iqr > 0 else 0
                        out_pct = (outliers / max(len(s), 1)) * 100.0
                        answer = (
                            f'Pada kolom {tcol}, median berada di {format_number(med)} (Q1={format_number(q1)}, Q3={format_number(q3)}). '
                            f'Terdeteksi {outliers:,} nilai outlier ({out_pct:.1f}%) di luar batas IQR [{format_number(lower)}, {format_number(upper)}].'
                        )
                        insight = (
                            f'Sebaran {tcol} menunjukkan {"keberadaan nilai ekstrem yang cukup mencolok" if outliers > 0 else "distribusi yang relatif terkendali tanpa outlier ekstrem"}.'
                        )
                        rec = (
                            f'Verifikasi {outliers:,} observasi ekstrem pada {tcol} untuk memastikan validitas pencatatan atau mengidentifikasi kasus khusus.'
                            if outliers > 0
                            else f'Pertahankan pemantauan rentang kuartil {tcol} sebagai baseline normal.'
                        )
                else:
                    fcol = targets[0] if targets else df.columns[0]
                    vc = df[fcol].fillna('Tidak Diketahui').astype(str).value_counts()
                    top_k = vc.index[0] if len(vc) > 0 else '-'
                    top_n = int(vc.iloc[0]) if len(vc) > 0 else 0
                    answer = f'Kolom {fcol} memiliki {len(vc):,} nilai unik; nilai terbanyak adalah "{top_k}" ({top_n:,} baris / {top_n / max(len(df), 1) * 100:.1f}%).'
                    insight = f'Pola distribusi pada {fcol} menunjukkan konsentrasi nilai dominan pada kategori "{top_k}".'
                    rec = f'Gunakan segmentasi berdasarkan {fcol} untuk memahami karakteristik kelompok mayoritas dan minoritas.'

        results.append({
            'id': q.pk,
            'order': q.order,
            'question_text': q.question_text,
            'analysis_type': q.get_analysis_type_display(),
            'target_columns': q.target_columns,
            'is_answerable': answerable,
            'answer_summary': answer,
            'insight_text': insight,
            'recommendation_text': rec,
        })

    return results


def generate_insights(df: pd.DataFrame, config: AnalysisConfig | None) -> list[dict[str, str]]:
    """Generate exactly four filter-aware findings for the Google Play dashboard."""
    if df.empty:
        return []

    findings: list[dict[str, str]] = []
    num_cols = _numeric_analysis_columns(df)
    metric_col = (
        config.primary_metric
        if (config and config.primary_metric in df.columns and pd.api.types.is_numeric_dtype(df[config.primary_metric]))
        else (num_cols[0] if num_cols else '')
    )
    sec_col = (
        config.secondary_metric
        if (config and config.secondary_metric in df.columns and config.secondary_metric != metric_col and pd.api.types.is_numeric_dtype(df[config.secondary_metric]))
        else (num_cols[1] if len(num_cols) > 1 else '')
    )
    rating_col = metric_col if _is_rating_column(metric_col) else _find_column(df, 'rating')
    reviews_col = sec_col if 'reviews' in sec_col.casefold() else _find_column(df, 'reviews')
    date_col = config.date_column if (config and config.date_column in df.columns) else ''
    cat_col = config.category_column if (config and config.category_column in df.columns) else ''

    # 1. Rating trend by Last Updated period
    if date_col and rating_col:
        dt_df = df.copy()
        dt_df['_dt'] = pd.to_datetime(dt_df[date_col], errors='coerce')
        dt_df = dt_df.dropna(subset=['_dt']).sort_values('_dt')
        if dt_df['_dt'].nunique() >= 2:
            dt_df['_metric'] = pd.to_numeric(dt_df[rating_col], errors='coerce')
            dt_df['_metric'] = dt_df['_metric'].where(dt_df['_metric'].between(1, 5))
            dt_df = dt_df.dropna(subset=['_metric'])
            if len(dt_df) >= 2:
                span = (dt_df['_dt'].max() - dt_df['_dt'].min()).days
                dt_df['_period'] = dt_df['_dt'].dt.to_period('M') if span > 90 else dt_df['_dt'].dt.floor('D')
                period_means = dt_df.groupby('_period')['_metric'].mean().dropna()
            else:
                period_means = pd.Series(dtype=float)
        else:
            period_means = pd.Series(dtype=float)
        if len(period_means) >= 2:
            first_period = period_means.index[0]
            last_period = period_means.index[-1]
            first_value = float(period_means.iloc[0])
            last_value = float(period_means.iloc[-1])
            pct = ((last_value - first_value) / abs(first_value) * 100.0) if first_value else 0.0
            direction = 'meningkat' if last_value > first_value else ('menurun' if last_value < first_value else 'stabil')
            highest_period = str(period_means.idxmax())
            lowest_period = str(period_means.idxmin())
            findings.append({
                'title': f'Pola {direction.capitalize()} Rating Antarperiode',
                'explanation': (
                    f'Berdasarkan {date_col}, rata-rata Rating valid berubah dari {format_number(first_value)} '
                    f'pada periode {first_period} menjadi {format_number(last_value)} pada periode {last_period} '
                    f'({pct:+.1f}% secara kronologis).'
                ),
                'supporting_metric': f'Tertinggi: {highest_period} ({format_number(float(period_means.max()))}) | Terendah: {lowest_period} ({format_number(float(period_means.min()))})',
                'interpretation': f'Temuan menunjukkan pola numerik {direction} pada periode terfilter, bukan bukti perubahan kualitas aplikasi secara langsung.',
                'recommendation': f'Tinjau distribusi Rating pada periode awal dan akhir serta periode tertinggi dan terendah untuk evaluasi lanjutan.',
            })

    # 2. Highest and lowest mean Rating by Category
    if cat_col and rating_col:
        grp = _category_aggregate(df, cat_col, rating_col)
        if len(grp) >= 2:
            top_category = str(grp.index[0])
            low_category = str(grp.index[-1])
            top_value = float(grp.iloc[0])
            low_value = float(grp.iloc[-1])
            app_col = _find_column(df, 'app')
            valid = df[[cat_col, rating_col] + ([app_col] if app_col else [])].copy()
            valid['_rating_valid'] = pd.to_numeric(valid[rating_col], errors='coerce')
            valid['_rating_valid'] = valid['_rating_valid'].where(valid['_rating_valid'].between(1, 5))
            valid = valid.dropna(subset=['_rating_valid'])
            top_rows = valid[valid[cat_col].astype(str) == top_category]
            low_rows = valid[valid[cat_col].astype(str) == low_category]
            top_apps = int(top_rows[app_col].dropna().astype(str).nunique()) if app_col else int(len(top_rows))
            low_apps = int(low_rows[app_col].dropna().astype(str).nunique()) if app_col else int(len(low_rows))
            findings.append({
                'title': 'Perbandingan Rata-rata Rating AntarKategori',
                'explanation': (
                    f'Kategori "{top_category}" memiliki rata-rata Rating tertinggi '
                    f'{format_number(top_value)} dari {top_apps:,} aplikasi valid, sedangkan '
                    f'"{low_category}" terendah {format_number(low_value)} dari {low_apps:,} aplikasi valid.'
                ),
                'supporting_metric': f'Selisih rata-rata: {format_number(top_value - low_value)} | Rating dipisahkan dari jumlah Reviews',
                'interpretation': f'Perbandingan membandingkan MEAN Rating valid 1–5 pada kategori yang tersedia di filter aktif.',
                'recommendation': f'Evaluasi distribusi Rating pada kategori "{low_category}" dan bandingkan secara deskriptif dengan "{top_category}" tanpa menyimpulkan penyebab.',
            })

    # 3. Rating IQR distribution
    if rating_col:
        stats = _rating_stats(df[rating_col])
        if stats['count'] >= 2:
            findings.append({
                'title': 'Karakteristik Distribusi dan Anomali Rating',
                'explanation': (
                    f'Mean {format_number(stats["mean"])}, median {format_number(stats["median"])}, '
                    f'Q1 {format_number(stats["q1"])}, Q3 {format_number(stats["q3"])}, '
                    f'IQR {format_number(stats["iqr"])}, batas bawah IQR {format_number(stats["lower"])}, '
                    f'dan batas atas IQR {format_number(stats["upper"])}.'
                ),
                'supporting_metric': f'Outlier IQR: {int(stats["outlier_count"]):,} ({stats["outlier_pct"]:.1f}% dari {int(stats["count"]):,} Rating valid)',
                'interpretation': (
                    'Batas IQR adalah batas statistik untuk mendeteksi outlier, bukan rentang Rating yang diperbolehkan.'
                    if int(stats['outlier_count']) == 0
                    else 'Nilai di luar batas IQR adalah outlier statistik dan belum otomatis berarti data salah.'
                    ),
                'recommendation': (
                    'Tinjau setiap Rating yang berada di luar batas IQR untuk memeriksa kesesuaian pencatatan.'
                    if int(stats['outlier_count']) > 0
                    else 'Tidak ditemukan outlier IQR; tetap gunakan mean dan median karena ketidakadaan outlier tidak menjamin data normal.'
                ),
            })

    # 4. Pearson correlation between Rating and Reviews
    if rating_col and reviews_col:
        pair = _rating_reviews_app_pairs(df, rating_col, reviews_col, _find_column(df, 'app'))
        if len(pair) >= 3 and pair['Rating'].nunique() >= 2 and pair['Reviews'].nunique() >= 2:
            r = float(pair['Rating'].corr(pair['Reviews']))
            strength, direction = _correlation_description(r)
            findings.append({
                'title': 'Keterkaitan Rating dan Reviews',
                'explanation': (
                    f'Koefisien korelasi Pearson antara Rating valid dan Reviews adalah r = {r:.3f}, '
                    f'dengan hubungan {direction} dan kekuatan {strength} pada {len(pair):,} pasangan data.'
                ),
                'supporting_metric': f'{len(pair):,} pasangan numerik valid dianalisis',
                'interpretation': (
                    'Nilai mendekati nol menunjukkan hampir tidak ada hubungan linear.'
                    if abs(r) < 0.2
                    else f'Hasil menunjukkan keterkaitan linear {direction} dengan kekuatan {strength}.'
                ),
                'recommendation': 'Gunakan Rating dan Reviews sebagai indikator pemantauan berpasangan; lakukan analisis lanjutan sebelum menyimpulkan hubungan penyebab.',
            })

    titles = ' '.join(item['title'] for item in findings)
    if 'Antarperiode' not in titles:
        findings.append({
            'title': 'Pola Rating Antarperiode',
            'explanation': 'Analisis perubahan antarperiode belum dapat dilakukan karena data Last Updated atau Rating valid tidak mencukupi.',
            'supporting_metric': f'Data terfilter saat ini memuat {len(df):,} record.',
            'interpretation': 'Minimal dua periode dengan Rating valid diperlukan untuk membandingkan rata-rata secara kronologis.',
            'recommendation': 'Perluas filter periode atau kategori agar tersedia minimal dua periode yang dapat dihitung.',
        })
    if 'Rata-rata Rating AntarKategori' not in titles:
        findings.append({
            'title': 'Perbandingan Rata-rata Rating AntarKategori',
            'explanation': 'Perbandingan kategori tertinggi dan terendah belum dapat dilakukan karena tidak ada minimal dua kategori dengan Rating valid.',
            'supporting_metric': f'Data terfilter saat ini memuat {len(df):,} record.',
            'interpretation': 'Temuan kategori memerlukan dua kelompok yang masing-masing memiliki Rating 1–5.',
            'recommendation': 'Sesuaikan filter Category atau perluas cakupan data agar perbandingan antar kategori dapat dihitung.',
        })
    if 'Distribusi dan Anomali Rating' not in titles:
        findings.append({
            'title': 'Karakteristik Distribusi dan Anomali Rating',
            'explanation': 'Mean, median, Q1, Q3, IQR, dan outlier belum dapat dihitung karena nilai Rating valid tidak mencukupi.',
            'supporting_metric': f'Data terfilter saat ini memuat {len(df):,} record.',
            'interpretation': 'Analisis IQR membutuhkan sampel Rating valid yang cukup pada rentang 1–5.',
            'recommendation': 'Perluas filter atau reset filter untuk mendapatkan sampel Rating valid yang memadai.',
        })
    if 'Keterkaitan Rating dan Reviews' not in titles:
        findings.append({
            'title': 'Keterkaitan Rating dan Reviews',
            'explanation': 'Korelasi Pearson belum dapat dihitung karena pasangan Rating-Reviews yang valid atau bervariasi tidak mencukupi.',
            'supporting_metric': f'Data terfilter saat ini memuat {len(df):,} record.',
            'interpretation': 'Analisis korelasi membutuhkan minimal tiga pasangan numerik dan variasi pada kedua variabel.',
            'recommendation': 'Perluas cakupan filter data atau pilih rentang dengan pasangan Rating dan Reviews yang memadai.',
        })

    return findings[:4]
