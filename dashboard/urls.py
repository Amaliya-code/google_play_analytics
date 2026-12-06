from django.urls import path
from . import views

app_name = 'dashboard'

urlpatterns = [
    path('', views.overview_view, name='overview'),
    path('admin-panel/', views.admin_dashboard_view, name='admin_dashboard'),
]
