from django.contrib import admin
from .models import AnalyticalQuestion, BusinessUnderstanding


class AnalyticalQuestionInline(admin.TabularInline):
    model = AnalyticalQuestion
    extra = 0


@admin.register(BusinessUnderstanding)
class BusinessUnderstandingAdmin(admin.ModelAdmin):
    list_display = ('dataset', 'updated_by', 'updated_at')
    inlines = [AnalyticalQuestionInline]
