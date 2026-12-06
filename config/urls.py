from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path('django-admin/', admin.site.urls),
    path('accounts/', include('accounts.urls')),
    path('datasets/', include('datasets.urls')),
    path('analytics/', include('analytics.urls')),
    path('insights/', include('insights.urls')),
    path('reports/', include('reports.urls')),
    path('', include('dashboard.urls')),
]
