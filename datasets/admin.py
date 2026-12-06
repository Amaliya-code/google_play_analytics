from django.contrib import admin
from .models import (
    AnalysisConfig,
    CleaningReport,
    Dataset,
    DatasetMetadata,
    UploadHistory,
)


@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    list_display = ('name', 'original_filename', 'is_active', 'is_cleaned', 'created_at')
    list_filter = ('is_active', 'is_cleaned')
    search_fields = ('name', 'original_filename')


@admin.register(DatasetMetadata)
class DatasetMetadataAdmin(admin.ModelAdmin):
    list_display = ('dataset', 'raw_rows', 'raw_cols', 'cleaned_rows', 'quality_score')


@admin.register(UploadHistory)
class UploadHistoryAdmin(admin.ModelAdmin):
    list_display = ('dataset_name', 'action', 'performed_by', 'created_at')
    list_filter = ('action',)


@admin.register(CleaningReport)
class CleaningReportAdmin(admin.ModelAdmin):
    list_display = ('dataset', 'created_by', 'created_at')


@admin.register(AnalysisConfig)
class AnalysisConfigAdmin(admin.ModelAdmin):
    list_display = ('dataset', 'date_column', 'primary_metric', 'category_column', 'region_column')
