from django.urls import path
from . import views

app_name = 'datasets'

urlpatterns = [
    path('', views.data_management_view, name='management'),
    path('preview-upload/', views.preview_upload_ajax, name='preview_upload'),
    path('upload/', views.upload_dataset_view, name='upload'),
    path('import/', views.import_dataset_view, name='import'),
    path('cleaning/', views.cleaning_redirect_view, name='cleaning_active'),
    path('<int:pk>/cleaning/', views.cleaning_view, name='cleaning'),
    path('<int:pk>/structure/', views.dataset_structure_view, name='structure'),
    path('<int:pk>/config/', views.analysis_config_view, name='config'),
    path('<int:pk>/activate/', views.activate_dataset_view, name='activate'),
    path('<int:pk>/replace/', views.replace_dataset_view, name='replace'),
    path('<int:pk>/delete/', views.delete_dataset_view, name='delete'),
]
