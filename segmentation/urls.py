"""
segmentation/urls.py
"""
from django.urls import path
from . import views

urlpatterns = [
    # POST /api/segment/   → envoyer un DICOM, recevoir les nodules
    path('segment/', views.segment_nodules, name='segment_nodules'),

    # GET /api/result/<job_id>/  → récupérer résultats d'un job
    path('result/<str:job_id>/', views.get_result, name='get_result'),
    
]