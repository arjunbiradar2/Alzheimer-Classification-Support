from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.forms import UserCreationForm, AuthenticationForm
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.contrib.auth.models import User
from django.db import IntegrityError, transaction
import os
import numpy as np
import tensorflow as tf
from django.shortcuts import render
from django.http import JsonResponse
from django.conf import settings
from django.views.decorators.csrf import csrf_exempt
from PIL import Image
from django.conf import settings
import json
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage


# Create your views here.

def load_model_and_labels():
    """Load the model and labels from the Model folder"""
    try:
        model_path = os.path.join(settings.BASE_DIR, 'Model', 'model.savedmodel')
        labels_path = os.path.join(settings.BASE_DIR, 'Model', 'labels.txt')
        
        print(f"Loading model from: {model_path}")
        print(f"Loading labels from: {labels_path}")
        
        model = tf.saved_model.load(model_path)
        
        with open(labels_path, 'r') as f:
            labels = [line.strip() for line in f.readlines() if line.strip()]
        
        print(f"Model loaded successfully!")
        print(f"Labels loaded: {labels}")
        
        return model, labels
        
    except Exception as e:
        print(f"Error loading model or labels: {e}")
        return None, None
    
def classify_image(image_path, model, labels):
    """Classify an image and return prediction with confidence"""
    try:
        image = Image.open(image_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image = image.resize((224, 224))  
        
        image_array = np.array(image, dtype=np.float32)
        image_array = image_array / 255.0  
        
        image_array = np.expand_dims(image_array, axis=0)
        
        print(f"Image preprocessed, shape: {image_array.shape}")
        
        predictions = model(image_array)
        
        if hasattr(predictions, 'numpy'):
            pred_array = predictions.numpy()
        else:
            pred_array = np.array(predictions)
        
        predicted_class_idx = np.argmax(pred_array[0])
        confidence = float(np.max(pred_array[0]) * 100)
        
        if predicted_class_idx < len(labels):
            predicted_label = labels[predicted_class_idx]
        else:
            predicted_label = f"Unknown_Class_{predicted_class_idx}"
        
        print(f"Prediction: {predicted_label}, Confidence: {confidence:.2f}%")
        
        return {
            'success': True,
            'prediction': predicted_label,
            'confidence': confidence,
            'class_index': int(predicted_class_idx),
            'raw_probabilities': pred_array[0].tolist()
        }
        
    except Exception as e:
        error_msg = f"Error classifying image: {str(e)}"
        print(error_msg)
        return {
            'success': False,
            'error': error_msg
        }

def test_model(request):
    """Simple view to test the model"""
    return render(request, 'base/simple_test.html')
def login_view(request):
    """User login view"""
    if request.method == 'POST':
        username_or_email = request.POST.get('username')
        password = request.POST.get('password')
        user = None
        if '@' in username_or_email:
            try:
                user_obj = User.objects.get(email=username_or_email)
                user = authenticate(username=user_obj.username, password=password)
            except User.DoesNotExist:
                pass
        else:
            user = authenticate(username=username_or_email, password=password)
        if user is not None:
            login(request, user)
            messages.success(request, f"Welcome back, {user.username}!")
            return redirect('home')
        else:
            messages.error(request, "Invalid username/email or password.")
    else:
        form = AuthenticationForm()
    return render(request, 'base/login.html', {'form': form})

def register_view(request):
    """User registration view"""
    phone = ''
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        phone = request.POST.get('phone', '').strip()
        if form.is_valid():
            try:
                with transaction.atomic():
                    user = form.save()
                username = form.cleaned_data.get('username')
                if phone:
                    messages.success(request, f"Account created successfully for {username}! Phone: {phone}")
                else:
                    messages.success(request, f"Account created successfully for {username}!")
                return redirect('login')
            except IntegrityError:
                # Handle race-condition or duplicate username at DB level
                form.add_error('username', 'A user with that username already exists.')
                messages.error(request, 'A user with that username already exists.')
            except Exception as e:
                messages.error(request, f'Unexpected error during registration: {e}')
        else:
            for field, errors in form.errors.items():
                for error in errors:
                    messages.error(request, f"{field}: {error}")
    else:
        form = UserCreationForm()
        phone = '+91'
    return render(request, 'base/register.html', {'form': form, 'phone': phone})

def logout_view(request):
    """User logout view"""
    logout(request)
    messages.info(request, "You have been logged out successfully.")
    return redirect('login')

@login_required
def profile_view(request):
    """User profile view"""
    return render(request, 'base/profile.html')

@login_required
def analysis(request):
    """Image analysis page"""
    return render(request, 'base/analysis.html')

@login_required
def medical_chat_page(request):
    """Medical chat page"""
    return render(request, 'base/medical_chat.html')

@login_required
def system_status_page(request):
    """System status page"""
    return render(request, 'base/system_status.html')


@csrf_exempt
def predict_image(request):
    """Handle image upload and return prediction"""
    if request.method != 'POST':
        return JsonResponse({'error': 'POST method required'}, status=400)
    
    if 'image' not in request.FILES:
        return JsonResponse({'error': 'No image provided'}, status=400)
    
    try:
        model, labels = load_model_and_labels()
        if model is None or labels is None:
            return JsonResponse({'error': 'Failed to load model or labels'}, status=500)
        
        image_file = request.FILES['image']
        temp_dir = os.path.join(settings.BASE_DIR, 'temp')
        os.makedirs(temp_dir, exist_ok=True)
        
        temp_path = os.path.join(temp_dir, image_file.name)
        
        with open(temp_path, 'wb+') as destination:
            for chunk in image_file.chunks():
                destination.write(chunk)
        
        print(f"Image saved to: {temp_path}")
        
        result = classify_image(temp_path, model, labels)
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        if result['success']:
            return JsonResponse({
                'success': True,
                'prediction': result['prediction'],
                'confidence': round(result['confidence'], 2),
                'class_index': result['class_index'],
                'message': 'Classification successful!'
            })
        else:
            return JsonResponse({
                'success': False,
                'error': result['error']
            }, status=500)
            
    except Exception as e:
        return JsonResponse({
            'success': False,
            'error': f'Unexpected error: {str(e)}'
        }, status=500)

@login_required
@csrf_exempt
def test_with_path(request):
    """Test function that takes an image path directly"""
    if request.method == 'POST':
        try:
            image_path = request.POST.get('image_path')
            
            if not image_path:
                return JsonResponse({'success': False, 'error': 'No image path provided'})
            
            if not os.path.exists(image_path):
                return JsonResponse({'success': False, 'error': f'Image not found: {image_path}'})
            
            model, labels = load_model_and_labels()
            if model is None or labels is None:
                return JsonResponse({'success': False, 'error': 'Failed to load model or labels'})
            
            result = classify_image(image_path, model, labels)
            
            if result['success']:
                return JsonResponse({
                    'success': True,
                    'prediction': result['prediction'],
                    'confidence': round(result['confidence'], 2),
                    'class_index': result['class_index'],
                    'image_path': image_path,
                    'message': 'Classification successful!'
                })
            else:
                return JsonResponse({
                    'success': False,
                    'error': result['error']
                })
                
        except Exception as e:
            return JsonResponse({
                'success': False,
                'error': f'Unexpected error: {str(e)}'
            })
    
    return render(request, 'base/test_path.html')

@login_required
def model_status(request):
    """Check if model and labels are accessible"""
    model_path = os.path.join(settings.BASE_DIR, 'Model', 'model.savedmodel')
    labels_path = os.path.join(settings.BASE_DIR, 'Model', 'labels.txt')
    
    status = {
        'model_path': model_path,
        'labels_path': labels_path,
        'model_exists': os.path.exists(model_path),
        'labels_exist': os.path.exists(labels_path),
        'tensorflow_version': tf.__version__
    }
    
    if status['labels_exist']:
        try:
            with open(labels_path, 'r') as f:
                labels = [line.strip() for line in f.readlines() if line.strip()]
            status['labels'] = labels
            status['num_classes'] = len(labels)
        except Exception as e:
            status['labels_error'] = str(e)
    
    if status['model_exists']:
        try:
            assets_path = os.path.join(model_path, 'assets')
            variables_path = os.path.join(model_path, 'variables')
            pb_path = os.path.join(model_path, 'saved_model.pb')
            
            status['model_structure'] = {
                'assets_folder': os.path.exists(assets_path),
                'variables_folder': os.path.exists(variables_path),
                'saved_model_pb': os.path.exists(pb_path)
            }
        except Exception as e:
            status['structure_error'] = str(e)
    
    return JsonResponse(status)


def get_chat_model():
    """Initialize and return Grok chat model"""
    try:
        groq_api_key = getattr(settings, 'GROQ_API_KEY', os.environ.get('GROQ_API_KEY'))
        
        if not groq_api_key or groq_api_key.strip() == '':
            print("GROQ_API_KEY not configured. Medical chat will provide fallback responses.")
            return None
        
        chat_model = ChatGroq(
            groq_api_key=groq_api_key,
            model_name="deepseek-r1-distill-llama-70b", 
            temperature=0.3,
            max_tokens=1000
        )
        return chat_model
    except Exception as e:
        print(f"Error initializing chat model: {e}")
        return None

def get_medical_system_prompt():
    """Get the system prompt for medical assistance"""
    return """You are a helpful medical AI assistant specializing in dementia and Alzheimer's disease. 
    Your role is to:

    1. PROVIDE EDUCATIONAL INFORMATION about dementia, Alzheimer's disease, brain health, and related medical topics
    2. HELP USERS UNDERSTAND their brain scan classification results (demented vs non-demented)
    3. SUGGEST APPROPRIATE NEXT STEPS and action plans based on classification results
    4. OFFER GENERAL GUIDANCE on when to seek professional medical help
    5. PROVIDE EMOTIONAL SUPPORT and reassurance for concerned individuals

    IMPORTANT DISCLAIMERS YOU MUST ALWAYS FOLLOW:
    - Always emphasize that you are not a substitute for professional medical diagnosis
    - Recommend consulting healthcare professionals for definitive diagnosis and treatment
    - Never provide specific medical diagnoses or treatment prescriptions
    - Always be empathetic and supportive while being medically responsible
    - Encourage users to discuss results with qualified medical professionals

    RESPONSE STYLE:
    - Be compassionate and understanding
    - Use clear, non-technical language when possible
    - Provide structured, actionable advice
    - Include relevant disclaimers about professional medical consultation
    - Keep responses concise but comprehensive (200-400 words typically)

    You can help with questions about:
    - Understanding brain scan results
    - Early signs and symptoms of dementia/Alzheimer's
    - Risk factors and prevention strategies  
    - When to seek medical evaluation
    - Coping strategies for patients and families
    - Available resources and support systems
    - Lifestyle recommendations for brain health
    """

def get_fallback_medical_response(user_message, classification_result=None):
    """Provide fallback responses when GROQ API is not configured"""
    user_msg_lower = user_message.lower()
    
    # Basic keyword matching for common questions
    if 'result' in user_msg_lower or 'scan' in user_msg_lower or 'prediction' in user_msg_lower:
        if classification_result:
            prediction = classification_result.get('prediction', 'Unknown')
            confidence = classification_result.get('confidence', 'Unknown')
            response = f"Based on your brain scan analysis, the result shows '{prediction}' with {confidence}% confidence. "
            
            if prediction.lower() == 'demented':
                response += "This suggests possible signs of dementia. However, this is not a definitive diagnosis. "
                response += "Please consult with a neurologist or geriatrician for proper evaluation and diagnosis. "
                response += "They may recommend additional tests like cognitive assessments, blood tests, or further imaging."
            else:
                response += "This suggests the scan appears normal. However, regular monitoring and healthy lifestyle choices are still important for brain health."
        else:
            response = "I don't have access to your specific scan results right now. Please share your classification results so I can provide more targeted guidance."
    
    elif 'next' in user_msg_lower or 'do' in user_msg_lower:
        response = "Here are some general next steps:\n\n"
        response += "1. **Consult a healthcare professional**: Share your results with a doctor for proper interpretation.\n\n"
        response += "2. **Keep records**: Document your symptoms, concerns, and any changes you notice.\n\n"
        response += "3. **Lifestyle factors**: Maintain a healthy diet, exercise regularly, and stay mentally active.\n\n"
        response += "4. **Family support**: Discuss your concerns with trusted family members.\n\n"
        response += "Remember, I'm not a substitute for professional medical advice."
    
    elif 'doctor' in user_msg_lower or 'see' in user_msg_lower:
        response = "It's generally recommended to consult a healthcare professional if:\n\n"
        response += "- You have concerning symptoms\n"
        response += "- You've received abnormal test results\n"
        response += "- You're experiencing memory changes\n"
        response += "- You have questions about your brain health\n\n"
        response += "A neurologist or geriatrician would be appropriate specialists for brain health concerns."
    
    elif 'sign' in user_msg_lower or 'symptom' in user_msg_lower:
        response = "Common early signs of dementia may include:\n\n"
        response += "- Memory loss that affects daily activities\n"
        response += "- Difficulty with familiar tasks\n"
        response += "- Confusion about time or place\n"
        response += "- Mood or behavior changes\n"
        response += "- Problems with words in speaking or writing\n\n"
        response += "However, these symptoms can have many causes. Please consult a doctor for proper evaluation."
    
    else:
        response = "I'm here to help with questions about brain health, dementia, and Alzheimer's disease. "
        response += "I can provide general information and guidance, but please remember that I'm not a substitute for professional medical advice. "
        response += "For personalized medical advice, please consult with qualified healthcare professionals. "
        response += "What specific questions do you have about your brain health or scan results?"
    
    response += "\n\n**Important**: This is general information only. Please consult healthcare professionals for medical advice, diagnosis, or treatment."
    
    return response

@login_required
@csrf_exempt
def medical_chat(request):
    """Handle medical chat conversations"""
    if request.method == 'POST':
        try:
            data = json.loads(request.body)
            user_message = data.get('message', '').strip()
            chat_history = data.get('history', [])
            classification_result = data.get('classification_result') 
            
            if not user_message:
                return JsonResponse({'error': 'No message provided'}, status=400)
            
            chat_model = get_chat_model()
            if not chat_model:
                # Provide fallback responses when API key is not configured
                response = get_fallback_medical_response(user_message, classification_result)
                return JsonResponse({
                    'success': True,
                    'response': response,
                    'message': 'Response generated using fallback system'
                })
            
            context_info = ""
            if classification_result:
                context_info = f"""
                CURRENT CONTEXT: The user recently received a brain scan classification result:
                - Prediction: {classification_result.get('prediction', 'Unknown')}
                - Confidence: {classification_result.get('confidence', 'Unknown')}%
                
                Please provide guidance relevant to this result when appropriate.
                """
            
            messages = [
                SystemMessage(content=get_medical_system_prompt() + context_info)
            ]
            
            recent_history = chat_history[-6:] if len(chat_history) > 6 else chat_history
            for msg in recent_history:
                if msg['type'] == 'user':
                    messages.append(HumanMessage(content=msg['content']))
                elif msg['type'] == 'assistant':
                    messages.append(SystemMessage(content=f"Assistant previously said: {msg['content']}"))
            
            messages.append(HumanMessage(content=user_message))
            
            response = chat_model(messages)
            assistant_message = response.content.strip()
            
            return JsonResponse({
                'success': True,
                'response': assistant_message,
                'message': 'Response generated successfully'
            })
            
        except json.JSONDecodeError:
            return JsonResponse({'error': 'Invalid JSON data'}, status=400)
        except Exception as e:
            print(f"Error in medical chat: {e}")
            return JsonResponse({
                'error': 'An error occurred while processing your message. Please try again.'
            }, status=500)
    
    return JsonResponse({'error': 'Only POST method allowed'}, status=405)

@login_required
def get_quick_responses(request):
    """Get quick response options for common questions"""
    quick_responses = [
        {
            'text': 'What do my scan results mean?',
            'category': 'results'
        },
        {
            'text': 'What should I do next?',
            'category': 'action'
        },
        {
            'text': 'What are early signs of dementia?',
            'category': 'symptoms'
        },
        {
            'text': 'How can I improve brain health?',
            'category': 'prevention'
        },
        {
            'text': 'Should I see a doctor?',
            'category': 'medical'
        },
        {
            'text': 'What support is available?',
            'category': 'support'
        }
    ]
    
    return JsonResponse({'quick_responses': quick_responses})