from django.conf import settings
from django.db import models
from datasets.models import Dataset


class BusinessUnderstanding(models.Model):
    """CRISP-DM Phase 1: Business Understanding tied to a specific Dataset."""

    dataset = models.OneToOneField(
        Dataset,
        on_delete=models.CASCADE,
        related_name='business_understanding',
    )
    background = models.TextField(blank=True)
    business_objective = models.TextField(blank=True)
    business_problem = models.TextField(blank=True)
    success_indicators = models.TextField(blank=True)
    updated_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
    )
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        return f'Business Understanding: {self.dataset.name}'


class AnalyticalQuestion(models.Model):
    """Data-grounded analytical questions derived from Business Understanding."""

    ANALYSIS_TYPE_CHOICES = [
        ('trend', 'Tren Waktu (Time Series)'),
        ('category_top', 'Kategori Tertinggi & Terendah'),
        ('category_compare', 'Perbandingan Antar Kategori / Wilayah'),
        ('correlation', 'Keterkaitan Dua Variabel Numerik'),
        ('distribution', 'Distribusi & Pemusatan Nilai'),
        ('anomaly', 'Deteksi Pola & Outlier'),
    ]

    business_understanding = models.ForeignKey(
        BusinessUnderstanding,
        on_delete=models.CASCADE,
        related_name='questions',
    )
    order = models.PositiveSmallIntegerField(default=1)
    question_text = models.CharField(max_length=300)
    analysis_type = models.CharField(
        max_length=30,
        choices=ANALYSIS_TYPE_CHOICES,
        default='distribution',
    )
    target_columns = models.JSONField(default=list)
    is_answerable = models.BooleanField(default=True)
    answer_summary = models.TextField(blank=True)
    insight_text = models.TextField(blank=True)
    recommendation_text = models.TextField(blank=True)

    class Meta:
        ordering = ['order', 'id']

    def __str__(self) -> str:
        return f'Q{self.order}: {self.question_text[:60]}'
