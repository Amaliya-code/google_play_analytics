from django.urls import path
from . import views

app_name = 'reports'

urlpatterns = [
    path('', views.export_page_view, name='export_page'),
    path('csv/', views.export_csv_view, name='export_csv'),
    path('pdf/', views.export_pdf_view, name='export_pdf'),
]
