from django.contrib import messages
from django.shortcuts import redirect, render

from accounts.decorators import is_admin_user
from analytics.views import _load_active_filtered_context
from datasets.models import Dataset
from datasets.services import load_dataset_dataframe
from .models import AnalyticalQuestion, BusinessUnderstanding
from .services import (
    ensure_business_understanding,
    evaluate_analytical_questions,
    generate_insights,
)


def business_understanding_view(request):
    """CRISP-DM Phase 1: Business Understanding page (Viewer reads; Admin can edit/configure)."""
    dataset = Dataset.objects.filter(is_active=True).select_related('metadata', 'analysis_config').first()
    if not dataset:
        return render(
            request,
            'insights/business_understanding.html',
            {'page_title': 'Business Understanding (CRISP-DM Tahap 1)'},
        )

    bu = ensure_business_understanding(dataset, user=request.user if is_admin_user(request.user) else None)
    df = load_dataset_dataframe(dataset, prefer_cleaned=True)
    all_columns = list(df.columns)
    filtered_ctx = _load_active_filtered_context(request)
    evaluated_df = filtered_ctx['filtered_df'] if filtered_ctx else df

    if request.method == 'POST':
        if not is_admin_user(request.user):
            messages.error(request, 'Hanya Administrator yang dapat mengubah konfigurasi Business Understanding.')
            return redirect('insights:business_understanding')

        action = request.POST.get('form_action', 'save_bu')
        if action == 'save_bu':
            bu.background = request.POST.get('background', '').strip()
            bu.business_objective = request.POST.get('business_objective', '').strip()
            bu.business_problem = request.POST.get('business_problem', '').strip()
            bu.success_indicators = request.POST.get('success_indicators', '').strip()
            bu.updated_by = request.user
            bu.save()
            messages.success(request, 'Dokumen Business Understanding berhasil diperbarui.')
        elif action == 'add_question':
            if bu.questions.count() >= 5:
                messages.warning(request, 'Maksimum 5 pertanyaan analitik telah tercapai. Hapus atau ubah pertanyaan yang ada.')
            else:
                q_text = request.POST.get('question_text', '').strip()
                a_type = request.POST.get('analysis_type', 'distribution')
                target_cols = [c for c in request.POST.getlist('target_columns') if c in all_columns]
                if not q_text:
                    messages.error(request, 'Teks pertanyaan analitik wajib diisi.')
                elif '?' not in q_text:
                    messages.error(request, 'Pertanyaan analitik harus ditulis dalam bentuk kalimat tanya.')
                elif not target_cols:
                    messages.error(request, 'Pilih minimal 1 kolom dataset yang valid agar pertanyaan dapat dijawab oleh data.')
                else:
                    next_order = (bu.questions.order_by('-order').first().order + 1) if bu.questions.exists() else 1
                    AnalyticalQuestion.objects.create(
                        business_understanding=bu,
                        order=next_order,
                        question_text=q_text,
                        analysis_type=a_type,
                        target_columns=target_cols,
                        is_answerable=True,
                    )
                    messages.success(request, 'Pertanyaan analitik berhasil ditambahkan.')
        elif action == 'delete_question':
            qid = request.POST.get('question_id')
            if bu.questions.count() <= 3:
                messages.warning(request, 'Setiap proyek analisis wajib mempertahankan minimal 3 pertanyaan analitik.')
            else:
                AnalyticalQuestion.objects.filter(pk=qid, business_understanding=bu).delete()
                messages.success(request, 'Pertanyaan analitik dihapus.')

        return redirect('insights:business_understanding')

    config = getattr(dataset, 'analysis_config', None)
    evaluated_questions = evaluate_analytical_questions(evaluated_df, bu, config)

    return render(
        request,
        'insights/business_understanding.html',
        {
            'dataset': dataset,
            'bu': bu,
            'evaluated_questions': evaluated_questions,
            'all_columns': all_columns,
            'analysis_type_choices': AnalyticalQuestion.ANALYSIS_TYPE_CHOICES,
            'page_title': 'Business Understanding (CRISP-DM Tahap 1)',
        },
    )


def insights_view(request):
    """Insight & Recommendation page (Viewer & Admin, strictly filter-aware)."""
    ctx = _load_active_filtered_context(request)
    if not ctx:
        return render(request, 'insights/insights.html', {'page_title': 'Insight & Rekomendasi'})

    dataset = ctx['dataset']
    bu = ensure_business_understanding(dataset)
    findings = generate_insights(ctx['filtered_df'], ctx['config'])
    evaluated_questions = evaluate_analytical_questions(ctx['filtered_df'], bu, ctx['config'])

    return render(
        request,
        'insights/insights.html',
        {
            'dataset': dataset,
            'bu': bu,
            'filter_options': ctx['filter_options'],
            'active_filters': ctx['active_filters'],
            'findings': findings,
            'evaluated_questions': evaluated_questions,
            'filtered_row_count': len(ctx['filtered_df']),
            'total_row_count': len(ctx['raw_df']),
            'page_title': 'Insight & Rekomendasi',
        },
    )
