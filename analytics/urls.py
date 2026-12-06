from django.urls import path
from . import views

app_name = 'analytics'

urlpatterns = [
    path('visualizations/', views.visualizations_view, name='visualizations'),
    path('eda/', views.eda_view, name='eda'),
]
