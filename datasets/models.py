import os
from django.conf import settings
from django.db import models, transaction


class Dataset(models.Model):
    """Uploaded CSV dataset stored on server with raw and cleaned file paths."""

    name = models.CharField(max_length=200)
    description = models.TextField(blank=True)
    original_file = models.FileField(upload_to='datasets/raw/')
    cleaned_file = models.FileField(upload_to='datasets/cleaned/', blank=True, null=True)
    original_filename = models.CharField(max_length=255)
    file_size = models.PositiveBigIntegerField(default=0)
    delimiter = models.CharField(max_length=5, default=',')
    encoding = models.CharField(max_length=32, default='utf-8')
    is_active = models.BooleanField(default=False)
    is_cleaned = models.BooleanField(default=False)
    uploaded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='uploaded_datasets',
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-is_active', '-updated_at']

    def __str__(self) -> str:
        status = 'Aktif' if self.is_active else 'Arsip'
        return f'{self.name} ({status})'

    def activate(self) -> None:
        """Mark this dataset as the single active dataset for the dashboard."""
        with transaction.atomic():
            Dataset.objects.exclude(pk=self.pk).filter(is_active=True).update(is_active=False)
            self.is_active = True
            self.save(update_fields=['is_active', 'updated_at'])

    def get_working_file_path(self) -> str | None:
        """Return cleaned file path if cleaned exists, otherwise original file path."""
        if self.is_cleaned and self.cleaned_file and os.path.exists(self.cleaned_file.path):
            return self.cleaned_file.path
        if self.original_file and os.path.exists(self.original_file.path):
            return self.original_file.path
        return None

    def get_original_file_path(self) -> str | None:
        if self.original_file and os.path.exists(self.original_file.path):
            return self.original_file.path
        return None

    @property
    def file_size_display(self) -> str:
        size = float(self.file_size or 0)
        for unit in ('B', 'KB', 'MB', 'GB'):
            if size < 1024.0:
                return f'{size:.1f} {unit}' if unit != 'B' else f'{int(size)} B'
            size /= 1024.0
        return f'{size:.1f} TB'


class DatasetMetadata(models.Model):
    """Structural profile and data quality metrics for a Dataset."""

    dataset = models.OneToOneField(
        Dataset,
        on_delete=models.CASCADE,
        related_name='metadata',
    )
    raw_rows = models.PositiveIntegerField(default=0)
    raw_cols = models.PositiveIntegerField(default=0)
    cleaned_rows = models.PositiveIntegerField(default=0)
    cleaned_cols = models.PositiveIntegerField(default=0)
    duplicate_count = models.PositiveIntegerField(default=0)
    cleaned_duplicate_count = models.PositiveIntegerField(default=0)
    missing_total = models.PositiveIntegerField(default=0)
    cleaned_missing_total = models.PositiveIntegerField(default=0)
    quality_score = models.FloatField(default=0.0)
    columns_info = models.JSONField(default=list)
    preview_rows = models.JSONField(default=list)
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        return f'Metadata: {self.dataset.name}'


class UploadHistory(models.Model):
    """Audit trail of dataset uploads, cleaning runs, replacements, and deletions."""

    ACTION_CHOICES = [
        ('upload', 'Upload Dataset Baru'),
        ('import', 'Impor Dataset Server'),
        ('clean', 'Pembersihan Data (Pandas)'),
        ('activate', 'Aktivasi Dataset'),
        ('replace', 'Penggantian Dataset'),
        ('delete', 'Hapus Dataset'),
        ('config', 'Pembaruan Konfigurasi Analisis'),
    ]

    dataset = models.ForeignKey(
        Dataset,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='history_entries',
    )
    dataset_name = models.CharField(max_length=200)
    action = models.CharField(max_length=20, choices=ACTION_CHOICES)
    performed_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
    )
    details = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self) -> str:
        return f'{self.get_action_display()} - {self.dataset_name}'


class CleaningReport(models.Model):
    """Before/after summary and detailed log of Pandas cleaning operations."""

    dataset = models.ForeignKey(
        Dataset,
        on_delete=models.CASCADE,
        related_name='cleaning_reports',
    )
    before_summary = models.JSONField(default=dict)
    after_summary = models.JSONField(default=dict)
    actions_taken = models.JSONField(default=list)
    config_used = models.JSONField(default=dict)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self) -> str:
        return f'Cleaning Report ({self.dataset.name}) @ {self.created_at:%Y-%m-%d %H:%M}'


class AnalysisConfig(models.Model):
    """Column role mapping and aggregation settings for dynamic KPI/chart/filter generation."""

    AGGREGATION_CHOICES = [
        ('sum', 'Total (Sum)'),
        ('mean', 'Rata-rata (Mean)'),
        ('count', 'Jumlah Record (Count)'),
    ]

    dataset = models.OneToOneField(
        Dataset,
        on_delete=models.CASCADE,
        related_name='analysis_config',
    )
    date_column = models.CharField(max_length=150, blank=True)
    primary_metric = models.CharField(max_length=150, blank=True)
    secondary_metric = models.CharField(max_length=150, blank=True)
    category_column = models.CharField(max_length=150, blank=True)
    region_column = models.CharField(max_length=150, blank=True)
    extra_filter_columns = models.JSONField(default=list)
    aggregation_method = models.CharField(
        max_length=20,
        choices=AGGREGATION_CHOICES,
        default='sum',
    )
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        return f'AnalysisConfig: {self.dataset.name}'
