import io
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from analytics.pdf_charts import render_pdf_charts
from analytics.services import compute_eda, compute_kpis
from datasets.models import AnalysisConfig, Dataset
from insights.services import (
    ensure_business_understanding,
    evaluate_analytical_questions,
    generate_insights,
)


def _safe_p(text: str) -> str:
    return escape(str(text or '')).replace('\n', '<br/>')


def dataframe_to_safe_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to UTF-8 CSV while guarding string cells against spreadsheet formula injection."""
    safe_df = df.copy()
    for col in safe_df.columns:
        if pd.api.types.is_datetime64_any_dtype(safe_df[col]):
            safe_df[col] = safe_df[col].dt.strftime('%Y-%m-%d %H:%M:%S').str.replace(' 00:00:00', '', regex=False)
        elif not pd.api.types.is_numeric_dtype(safe_df[col]) and not pd.api.types.is_bool_dtype(safe_df[col]):
            safe_df[col] = safe_df[col].apply(
                lambda v: f"'{v}" if isinstance(v, str) and v.startswith(('=', '+', '-', '@')) else v
            )
    return safe_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8-sig')


def generate_analysis_pdf_bytes(
    dataset: Dataset,
    df: pd.DataFrame,
    config: AnalysisConfig | None,
    active_filters: dict,
    total_unfiltered_rows: int,
) -> bytes:
    """Build a complete CRISP-DM Analytics Report PDF via ReportLab from active/filtered data."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title=f'Laporan Analitik - {dataset.name}',
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'ReportTitle',
        parent=styles['Heading1'],
        fontSize=17,
        textColor=colors.HexColor('#0F172A'),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontSize=12.5,
        textColor=colors.HexColor('#1D4ED8'),
        spaceBefore=12,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        'BodyTextCustom',
        parent=styles['Normal'],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#1E293B'),
        spaceAfter=4,
    )
    small_style = ParagraphStyle(
        'SmallMuted',
        parent=styles['Normal'],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor('#475569'),
    )

    story = []
    story.append(Paragraph('LAPORAN ANALITIK & VISUALISASI DATA (CRISP-DM)', title_style))
    filter_desc = (
        'Terfilter (' + ', '.join(active_filters.get('summary_parts', [])) + ')'
        if active_filters.get('is_filtered')
        else 'Seluruh Dataset Aktif (Tanpa Filter)'
    )

    # 1. Identitas Dataset
    story.append(Paragraph('1. Identitas Dataset', h2_style))
    meta_rows = [
        ['Nama Dataset', _safe_p(dataset.name)],
        ['File Asli', _safe_p(dataset.original_filename)],
        ['Sumber Olahan', 'Cleaned CSV (Pandas)' if dataset.is_cleaned else 'Original CSV'],
        ['Cakupan Data Laporan', _safe_p(filter_desc)],
        ['Jumlah Baris / Kolom', f'{len(df):,} baris (dari {total_unfiltered_rows:,} total) | {df.shape[1]} kolom'],
    ]
    meta_table = Table([[Paragraph(r[0], body_style), Paragraph(r[1], body_style)] for r in meta_rows], colWidths=[4.5 * cm, 12.5 * cm])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F1F5F9')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('PADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(meta_table)

    # 2. Business Understanding
    bu = ensure_business_understanding(dataset)
    story.append(Paragraph('2. Business Understanding (CRISP-DM Tahap 1)', h2_style))
    story.append(Paragraph(f'<b>Latar Belakang:</b> {_safe_p(bu.background)}', body_style))
    story.append(Paragraph(f'<b>Tujuan Bisnis:</b> {_safe_p(bu.business_objective)}', body_style))
    story.append(Paragraph(f'<b>Permasalahan Bisnis:</b> {_safe_p(bu.business_problem)}', body_style))
    story.append(Paragraph(f'<b>Indikator Keberhasilan:</b> {_safe_p(bu.success_indicators)}', body_style))

    # 3. Pertanyaan Analitik & Jawaban
    evaluated_questions = evaluate_analytical_questions(df, bu, config)
    story.append(Paragraph('3. Pertanyaan Analitik & Hasil Jawaban Data', h2_style))
    for q in evaluated_questions:
        story.append(Paragraph(f'<b>P{q["order"]}: {_safe_p(q["question_text"])}</b>', body_style))
        story.append(Paragraph(f'Jawaban: {_safe_p(q["answer_summary"])}', small_style))
        story.append(Spacer(1, 3))

    # 4. Ringkasan KPI
    kpis = compute_kpis(df, config, total_unfiltered_rows=total_unfiltered_rows)
    story.append(Paragraph('4. Ringkasan KPI Aktual', h2_style))
    kpi_table_data = [[
        Paragraph('<b>Indikator</b>', body_style),
        Paragraph('<b>Nilai Aktual</b>', body_style),
        Paragraph('<b>Keterangan</b>', body_style),
    ]]
    for k in kpis:
        kpi_table_data.append([
            Paragraph(_safe_p(k['title']), small_style),
            Paragraph(f'<b>{_safe_p(k["value"])}</b>', body_style),
            Paragraph(_safe_p(k['description']), small_style),
        ])
    kpi_table = Table(kpi_table_data, colWidths=[4.8 * cm, 3.6 * cm, 8.6 * cm])
    kpi_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F172A')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('PADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(kpi_table)

    # Fix header text color inside Paragraph for KPI header
    kpi_table_data[0] = [
        Paragraph('<font color="white"><b>Indikator</b></font>', body_style),
        Paragraph('<font color="white"><b>Nilai Aktual</b></font>', body_style),
        Paragraph('<font color="white"><b>Keterangan</b></font>', body_style),
    ]
    kpi_table = Table(kpi_table_data, colWidths=[4.8 * cm, 3.6 * cm, 8.6 * cm])
    kpi_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F172A')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('PADDING', (0, 0), (-1, -1), 5),
    ]))
    story[-1] = kpi_table

    # 5. Hasil EDA
    eda = compute_eda(df, dataset)
    info = eda['dataset_info']
    story.append(Paragraph('5. Ringkasan Exploratory Data Analysis (EDA)', h2_style))
    story.append(Paragraph(
        f'Skor Kualitas Data: <b>{info["quality_score"]}%</b> | Kelengkapan: {info["completeness_pct"]}% | '
        f'Keunikan: {info["uniqueness_pct"]}% | Missing: {info["missing_total"]:,} | Duplikat: {info["duplicate_count"]:,}',
        body_style,
    ))
    if eda['descriptive_stats']:
        stat_rows = [[
            Paragraph('<font color="white"><b>Kolom</b></font>', small_style),
            Paragraph('<font color="white"><b>Mean</b></font>', small_style),
            Paragraph('<font color="white"><b>Median</b></font>', small_style),
            Paragraph('<font color="white"><b>Std</b></font>', small_style),
            Paragraph('<font color="white"><b>Min</b></font>', small_style),
            Paragraph('<font color="white"><b>Max</b></font>', small_style),
        ]]
        for st in eda['descriptive_stats'][:8]:
            stat_rows.append([
                Paragraph(_safe_p(st['column']), small_style),
                Paragraph(f"{st['mean']:,.2f}", small_style),
                Paragraph(f"{st['median']:,.2f}", small_style),
                Paragraph(f"{st['std']:,.2f}", small_style),
                Paragraph(f"{st['min']:,.2f}", small_style),
                Paragraph(f"{st['max']:,.2f}", small_style),
            ])
        stat_table = Table(stat_rows, colWidths=[4.2 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.6 * cm, 2.7 * cm])
        stat_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1E293B')),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')]),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        story.append(stat_table)

    # 6. Grafik Utama
    chart_imgs = render_pdf_charts(df, config)
    if chart_imgs:
        story.append(Paragraph('6. Visualisasi Data Utama', h2_style))
        for caption, img_buf in chart_imgs:
            story.append(Paragraph(f'<b>{_safe_p(caption)}</b>', small_style))
            story.append(Image(img_buf, width=16.5 * cm, height=7.0 * cm, kind='proportional'))
            story.append(Spacer(1, 5))

    # 7 & 8. Insight & Rekomendasi
    findings = generate_insights(df, config)
    story.append(Paragraph('7. Insight & Rekomendasi Berbasis Data Aktual', h2_style))
    if findings:
        for idx, item in enumerate(findings, start=1):
            story.append(Paragraph(f'<b>{idx}. {_safe_p(item["title"])}</b>', body_style))
            story.append(Paragraph(f'Temuan: {_safe_p(item["explanation"])} ({_safe_p(item["supporting_metric"])})', small_style))
            story.append(Paragraph(f'Interpretasi: {_safe_p(item["interpretation"])}', small_style))
            story.append(Paragraph(f'Rekomendasi: {_safe_p(item["recommendation"])}', small_style))
            story.append(Spacer(1, 4))
    else:
        story.append(Paragraph('Jumlah observasi pada cakupan filter saat ini belum mencukupi untuk menyusun insight statistik.', body_style))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()
    return pdf_bytes
