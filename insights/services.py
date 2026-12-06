from typing import Any

import numpy as np
import pandas as pd

from analytics.services import _numeric_analysis_columns, format_number
from datasets.models import AnalysisConfig, Dataset
from datasets.services import load_dataset_dataframe
from .models import AnalyticalQuestion, BusinessUnderstanding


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

    if not bu.questions.exists() and not df.empty:
        questions_seed: list[dict[str, Any]] = []
        target_label = metric_col or 'jumlah record'

        if date_col:
            questions_seed.append({
                'question_text': f'Bagaimana perkembangan {target_label} dari waktu ke waktu berdasarkan kolom {date_col}?',
                'analysis_type': 'trend',
                'target_columns': [c for c in (date_col, metric_col) if c],
            })
        if cat_col:
            questions_seed.append({
                'question_text': f'Kelompok {cat_col} mana yang menunjukkan {target_label} tertinggi dan terendah?',
                'analysis_type': 'category_top',
                'target_columns': [c for c in (cat_col, metric_col) if c],
            })
        if reg_col:
            questions_seed.append({
                'question_text': f'Bagaimana perbandingan capaian {target_label} antar wilayah pada kolom {reg_col}?',
                'analysis_type': 'category_compare',
                'target_columns': [c for c in (reg_col, metric_col) if c],
            })
        if metric_col and sec_col:
            questions_seed.append({
                'question_text': f'Apakah terdapat keterkaitan antara {metric_col} dan {sec_col}?',
                'analysis_type': 'correlation',
                'target_columns': [metric_col, sec_col],
            })
        if metric_col:
            questions_seed.append({
                'question_text': f'Bagaimana distribusi nilai serta keberadaan outlier pada variabel {metric_col}?',
                'analysis_type': 'anomaly',
                'target_columns': [metric_col],
            })

        # Ensure at least 3 questions when dataset has columns even without date/metric
        if len(questions_seed) < 3:
            for col in df.columns:
                if len(questions_seed) >= 3:
                    break
                if not any(col in q['target_columns'] for q in questions_seed):
                    questions_seed.append({
                        'question_text': f'Bagaimana distribusi dan variasi nilai pada kolom {col}?',
                        'analysis_type': 'distribution',
                        'target_columns': [col],
                    })

        for idx, item in enumerate(questions_seed[:5], start=1):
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
                    agg = tmp.groupby('_p')[mcol].sum() if mcol else tmp.groupby('_p').size()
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
                    insight = f'Pola pergerakan menunjukkan fluktuasi dengan kecenderungan {direction} sepanjang {len(agg)} periode pengamatan.'
                    rec = f'Fokuskan peninjauan operasional pada periode puncak ({peak_p}) serta periode dengan penurunan tajam.'

        elif atype in ('category_top', 'category_compare'):
            gcol = next((c for c in targets if not pd.api.types.is_numeric_dtype(df[c])), cat_col if atype == 'category_top' else (reg_col or cat_col))
            mcol = next((c for c in targets if pd.api.types.is_numeric_dtype(df[c])), metric_col)
            if not gcol or gcol not in df.columns:
                answerable = False
                answer = 'Kolom kategori atau wilayah yang relevan tidak tersedia.'
                insight = 'Perbandingan kelompok memerlukan kolom kategorikal dengan minimal 2 kelompok.'
                rec = 'Pilih kolom kategori yang sesuai pada Konfigurasi Analisis.'
            else:
                if mcol and mcol in df.columns:
                    grp = df.groupby(gcol, dropna=False)[mcol].sum().sort_values(ascending=False)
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
                    total_val = float(grp.sum())
                    top_share = (top_val / total_val * 100.0) if total_val != 0 else 0.0
                    bot_name = str(grp.index[-1])
                    bot_val = float(grp.iloc[-1])
                    answer = (
                        f'Nilai {label_m} tertinggi dicapai oleh "{top_name}" sebesar {format_number(top_val)} '
                        f'({top_share:.1f}% dari total), sedangkan terendah adalah "{bot_name}" sebesar {format_number(bot_val)} '
                        f'dari {len(grp)} kelompok {gcol}.'
                    )
                    insight = f'Terdapat selisih {format_number(top_val - bot_val)} antara kelompok tertinggi dan terendah pada dimensi {gcol}.'
                    rec = f'Prioritaskan evaluasi praktik terbaik pada "{top_name}" dan tinjau potensi peningkatan pada "{bot_name}".'

        elif atype == 'correlation':
            num_targets = [c for c in targets if pd.api.types.is_numeric_dtype(df[c])]
            c1 = num_targets[0] if len(num_targets) >= 1 else metric_col
            c2 = num_targets[1] if len(num_targets) >= 2 else sec_col
            if not c1 or not c2 or c1 == c2:
                answerable = False
                answer = 'Diperlukan minimal 2 kolom numerik berbeda untuk menghitung korelasi.'
                insight = 'Dataset saat ini tidak mencukupi untuk analisis hubungan bivariat numerik.'
                rec = 'Tambahkan atau petakan metrik numerik sekunder jika tersedia.'
            else:
                pair = df[[c1, c2]].dropna()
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
                    insight = f'Variabel {c1} dan {c2} memiliki keterkaitan linear kategori {strength}; nilai r tidak membuktikan hubungan sebab-akibat.'
                    rec = f'Gunakan {c1} dan {c2} sebagai indikator pemantauan berpasangan dalam evaluasi performa.'

        else:  # distribution / anomaly
            tcol = next((c for c in targets if pd.api.types.is_numeric_dtype(df[c])), metric_col)
            if tcol and tcol in df.columns and df[tcol].dropna().nunique() >= 2:
                s = df[tcol].dropna().astype(float)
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
    """
    Generate 3-5 objective, data-backed findings strictly from the active/filtered DataFrame.
    Never uses causal claims ('menyebabkan') for observational correlations and never fabricates findings.
    """
    if df.empty or len(df) < 2:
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
    date_col = config.date_column if (config and config.date_column in df.columns) else ''
    cat_col = config.category_column if (config and config.category_column in df.columns) else ''
    reg_col = config.region_column if (config and config.region_column in df.columns) else ''

    # 1. Time Trend Insight
    if date_col:
        dt_df = df.copy()
        dt_df['_dt'] = pd.to_datetime(dt_df[date_col], errors='coerce')
        dt_df = dt_df.dropna(subset=['_dt']).sort_values('_dt')
        if dt_df['_dt'].nunique() >= 2:
            span = (dt_df['_dt'].max() - dt_df['_dt'].min()).days
            dt_df['_p'] = dt_df['_dt'].dt.to_period('M') if span > 90 else dt_df['_dt'].dt.floor('D')
            agg = dt_df.groupby('_p')[metric_col].sum() if metric_col else dt_df.groupby('_p').size()
            if len(agg) >= 2:
                mid = len(agg) // 2
                prev_avg = float(agg.iloc[:mid].mean())
                curr_avg = float(agg.iloc[mid:].mean())
                pct = ((curr_avg - prev_avg) / abs(prev_avg) * 100.0) if prev_avg != 0 else 0.0
                trend_word = 'Peningkatan' if pct >= 0 else 'Penurunan'
                findings.append({
                    'title': f'Pola {trend_word} {metric_col or "Aktivitas Record"} Antarperiode',
                    'explanation': (
                        f'Rata-rata nilai per periode pada paruh kedua ({format_number(curr_avg)}) '
                        f'menunjukkan pola {"lebih tinggi" if pct >= 0 else "lebih rendah"} dibandingkan paruh pertama ({format_number(prev_avg)}) '
                        f'berdasarkan kolom {date_col}.'
                    ),
                    'supporting_metric': f'{pct:+.1f}% perubahan rata-rata antarparuh periode (puncak pada {agg.idxmax()}: {format_number(float(agg.max()))})',
                    'interpretation': f'Data menunjukkan pola perubahan {trend_word.lower()} secara agregat dari waktu ke waktu pada periode yang dipilih.',
                    'recommendation': f'Lakukan peninjauan faktor operasional pada periode puncak ({agg.idxmax()}) dan periode terendah ({agg.idxmin()}) untuk menjaga konsistensi capaian.',
                })

    # 2. Highest & Lowest Category Insight
    group_col = cat_col or reg_col
    if not group_col:
        for c in df.columns:
            if not pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_datetime64_any_dtype(df[c]):
                if 2 <= df[c].nunique(dropna=True) <= 30:
                    group_col = c
                    break

    if group_col:
        if metric_col:
            grp = df.groupby(group_col, dropna=False)[metric_col].sum().sort_values(ascending=False)
            m_label = metric_col
        else:
            grp = df[group_col].fillna('Tidak Diketahui').astype(str).value_counts()
            m_label = 'jumlah record'

        if len(grp) >= 2:
            top_k, top_v = str(grp.index[0]), float(grp.iloc[0])
            bot_k, bot_v = str(grp.index[-1]), float(grp.iloc[-1])
            tot_v = float(grp.sum())
            top_share = (top_v / tot_v * 100.0) if tot_v != 0 else 0.0
            bot_share = (bot_v / tot_v * 100.0) if tot_v != 0 else 0.0
            findings.append({
                'title': f'Konsentrasi {m_label} pada Kelompok "{top_k}"',
                'explanation': (
                    f'Dalam dimensi {group_col}, kelompok "{top_k}" mencatat nilai {m_label} tertinggi ({format_number(top_v)}), '
                    f'sedangkan "{bot_k}" mencatat nilai terendah ({format_number(bot_v)}).'
                ),
                'supporting_metric': f'Kontribusi "{top_k}": {top_share:.1f}% vs "{bot_k}": {bot_share:.1f}% dari total ({len(grp)} kelompok)',
                'interpretation': f'Terdapat ketimpangan kontribusi sebesar {top_share - bot_share:.1f} poin persentase antara kelompok tertinggi dan terendah.',
                'recommendation': f'Pertahankan kapasitas dan alokasi sumber daya pada "{top_k}", serta evaluasi hambatan atau potensi pertumbuhan pada kelompok "{bot_k}".',
            })

    # 3. Regional Insight (if distinct from category)
    if reg_col and reg_col != group_col:
        if metric_col:
            rgrp = df.groupby(reg_col, dropna=False)[metric_col].sum().sort_values(ascending=False)
            m_label = metric_col
        else:
            rgrp = df[reg_col].fillna('Tidak Diketahui').astype(str).value_counts()
            m_label = 'jumlah record'
        if len(rgrp) >= 2:
            top_r, top_rv = str(rgrp.index[0]), float(rgrp.iloc[0])
            tot_rv = float(rgrp.sum())
            share_r = (top_rv / tot_rv * 100.0) if tot_rv != 0 else 0.0
            findings.append({
                'title': f'Perbandingan Performa Wilayah ({reg_col})',
                'explanation': f'Wilayah "{top_r}" merupakan kontributor terbesar untuk {m_label} di antara {len(rgrp)} wilayah yang tercatat.',
                'supporting_metric': f'{top_r}: {format_number(top_rv)} ({share_r:.1f}% dari total {format_number(tot_rv)})',
                'interpretation': 'Sebaran geografis menunjukkan pola konsentrasi capaian yang tidak merata antarwilayah.',
                'recommendation': f'Jadikan strategi distribusi pada wilayah "{top_r}" sebagai acuan evaluasi untuk wilayah dengan kontribusi lebih rendah.',
            })

    # 4. Numeric Distribution & Outlier Insight
    if metric_col and df[metric_col].dropna().nunique() >= 3:
        s = df[metric_col].dropna().astype(float)
        mean_v = float(s.mean())
        med_v = float(s.median())
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = int(((s < lower) | (s > upper)).sum()) if iqr > 0 else 0
        out_pct = (outliers / max(len(s), 1)) * 100.0
        skew = float(s.skew()) if len(s) > 2 else 0.0
        skew_desc = 'condong ke kanan (skew positif)' if skew > 0.5 else ('condong ke kiri (skew negatif)' if skew < -0.5 else 'relatif simetris')
        findings.append({
            'title': f'Karakteristik Distribusi & Anomali {metric_col}',
            'explanation': (
                f'Variabel {metric_col} memiliki rata-rata {format_number(mean_v)} dan median {format_number(med_v)} ({skew_desc}). '
                f'Sebanyak {outliers:,} observasi berada di luar rentang normal IQR.'
            ),
            'supporting_metric': f'Outlier: {outliers:,} baris ({out_pct:.1f}%) | Batas IQR: [{format_number(lower)}, {format_number(upper)}]',
            'interpretation': (
                'Keberadaan nilai ekstrem menunjukkan pola variasi tinggi yang memengaruhi nilai rata-rata.'
                if outliers > 0
                else 'Distribusi nilai relatif konsisten dalam rentang kuartil normal.'
            ),
            'recommendation': (
                'Audit observasi outlier untuk memisahkan kasus bernilai tinggi yang sah dari potensi kesalahan pencatatan.'
                if outliers > 0
                else 'Gunakan nilai rata-rata dan median secara bersamaan sebagai tolok ukur pemantauan rutin.'
            ),
        })

    # 5. Correlation Insight (strictly non-causal)
    if metric_col and sec_col:
        pair = df[[metric_col, sec_col]].dropna()
        if len(pair) >= 3 and pair[metric_col].nunique() >= 2 and pair[sec_col].nunique() >= 2:
            r = float(pair[metric_col].corr(pair[sec_col]))
            abs_r = abs(r)
            strength = 'kuat' if abs_r >= 0.7 else ('sedang' if abs_r >= 0.4 else ('lemah' if abs_r >= 0.2 else 'sangat lemah'))
            direction = 'positif (searah)' if r >= 0 else 'negatif (berlawanan arah)'
            findings.append({
                'title': f'Keterkaitan Antara {metric_col} dan {sec_col}',
                'explanation': (
                    f'Hasil uji korelasi Pearson menunjukkan bahwa {metric_col} dan {sec_col} memiliki keterkaitan {direction} '
                    f'dengan tingkat kekuatan {strength}.'
                ),
                'supporting_metric': f'Koefisien Korelasi Pearson r = {r:.3f} (dari {len(pair):,} pasangan data)',
                'interpretation': (
                    f'Pergerakan {metric_col} berhubungan secara {direction} dengan {sec_col}, '
                    f'namun korelasi ini menunjukkan pola keterkaitan statistik dan bukan hubungan sebab-akibat langsung.'
                ),
                'recommendation': f'Pantau kedua indikator ({metric_col} dan {sec_col}) secara bersamaan dalam evaluasi berkala serta lakukan analisis lanjutan sebelum menyimpulkan faktor pemicu.',
            })

    return findings[:5]
