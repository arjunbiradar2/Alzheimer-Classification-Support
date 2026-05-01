from django.urls import path
from . import views

urlpatterns = [
    path('', views.analysis, name='home'),
    path('login/', views.login_view, name='login'),
    path('register/', views.register_view, name='register'),
    path('logout/', views.logout_view, name='logout'),
    path('profile/', views.profile_view, name='profile'),
    path('analysis/', views.analysis, name='analysis'),
    path('medical-chat/', views.medical_chat_page, name='medical_chat_page'),
    path('system-status/', views.system_status_page, name='system_status_page'),
    path('simple-test/', views.test_model, name='test_model'),
    
    path('predict-image/', views.predict_image, name='predict_image'),
    path('test-path/', views.test_with_path, name='test_path'),
    path('model-status/', views.model_status, name='model_status'),

    path('medical-chat-api/', views.medical_chat, name='medical_chat'),
    path('quick-responses/', views.get_quick_responses, name='quick_responses'),
]