from django.urls import path
from . import views

app_name = 'insights'

urlpatterns = [
    path('business-understanding/', views.business_understanding_view, name='business_understanding'),
    path('insights/', views.insights_view, name='list'),
]
