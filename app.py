import numpy as np
import cv2
import os
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import ZeroPadding2D, Convolution2D, MaxPooling2D, Flatten, Activation, Dropout
from tensorflow.keras.models import Sequential
import joblib
import matplotlib.pyplot as plt
import gradio as gr
from PIL import Image
import io

# ==================== CONFIGURATION ====================
# Path to saved models and preprocessing files
MODEL_PATH = "best_individual_model_actress.keras"
SCALER_PATH = "scaler_actress.pkl"
LABEL_ENCODER_PATH = "label_encoder_actress.npy"
VGG_WEIGHTS_PATH = "vgg_face_weights.h5"
ACTOR_NAMES_FILE = "actress_names.txt"  # Text file with list of actors

# Optional: For ensemble prediction
USE_ENSEMBLE = True  # Set to False to use only the best individual model
ENSEMBLE_WEIGHTS_PATH = "ensemble_weights_actress.npy"
MODEL1_PATH = "best_model1_actress.keras"
MODEL2_PATH = "best_model2_actress.keras"
MODEL3_PATH = "best_model3_actress.keras"

# Number of top predictions to show
TOP_K = 5
# =======================================================

# Global variables to store loaded models
vgg_face_descriptor = None
scaler = None
label_classes = None
model = None
models = None
ensemble_weights = None

def vgg_face():
    """VGG Face model architecture"""
    model = Sequential()
    model.add(ZeroPadding2D((1,1), input_shape=(224,224, 3)))
    model.add(Convolution2D(64, (3, 3), activation='relu'))
    model.add(ZeroPadding2D((1,1)))
    model.add(Convolution2D(64, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2,2), strides=(2,2)))

    model.add(ZeroPadding2D((1,1)))
    model.add(Convolution2D(128, (3, 3), activation='relu'))
    model.add(ZeroPadding2D((1,1)))
    model.add(Convolution2D(128, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2,2), strides=(2,2)))

    model.add(ZeroPadding2D((1,1)))
    model.add(Convolution2D(256, (3, 3), activation='relu'))
    model.add(ZeroPadding2D((1,1)))
    model.add(Convolution2D(256, (3, 3), activation='relu'))
    model.add(ZeroPadding2D((1,1)))
    model.add(Convolution2D(256, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2,2), strides=(2,2)))

    model.add(ZeroPadding2D((1,1)))
    model.add(Convolution2D(512, (3, 3), activation='relu'))
    model.add(ZeroPadding2D((1,1)))
    model.add(Convolution2D(512, (3, 3), activation='relu'))
    model.add(ZeroPadding2D((1,1)))
    model.add(Convolution2D(512, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2,2), strides=(2,2)))

    model.add(ZeroPadding2D((1,1)))
    model.add(Convolution2D(512, (3, 3), activation='relu'))
    model.add(ZeroPadding2D((1,1)))
    model.add(Convolution2D(512, (3, 3), activation='relu'))
    model.add(ZeroPadding2D((1,1)))
    model.add(Convolution2D(512, (3, 3), activation='relu'))
    model.add(MaxPooling2D((2,2), strides=(2,2)))

    model.add(Convolution2D(4096, (7, 7), activation='relu'))
    model.add(Dropout(0.5))
    model.add(Convolution2D(4096, (1, 1), activation='relu'))
    model.add(Dropout(0.5))
    model.add(Convolution2D(2622, (1, 1)))
    model.add(Flatten())
    model.add(Activation('softmax'))
    return model

def load_models():
    """Load all required models and preprocessing objects"""
    global vgg_face_descriptor, scaler, label_classes, model, models, ensemble_weights
    
    print("Loading models...")
    
    # Load VGG Face model
    vgg_model = vgg_face()
    vgg_model.load_weights(VGG_WEIGHTS_PATH)
    vgg_face_descriptor = Model(inputs=vgg_model.layers[0].input, outputs=vgg_model.layers[-2].output)
    
    # Load scaler
    scaler = joblib.load(SCALER_PATH)
    
    # Load label encoder
    label_classes = np.load(LABEL_ENCODER_PATH, allow_pickle=True)
    
    # Load classification models
    if USE_ENSEMBLE:
        try:
            model1 = load_model(MODEL1_PATH)
            model2 = load_model(MODEL2_PATH)
            model3 = load_model(MODEL3_PATH)
            ensemble_weights = np.load(ENSEMBLE_WEIGHTS_PATH)
            models = [model1, model2, model3]
            print(f"Ensemble models loaded successfully")
        except Exception as e:
            print(f"Error loading ensemble: {e}. Using single model.")
            model = load_model(MODEL_PATH)
    else:
        model = load_model(MODEL_PATH)
    
    print("All models loaded successfully!")

def load_actor_names():
    """Load actor names from text file"""
    try:
        if os.path.exists(ACTOR_NAMES_FILE):
            with open(ACTOR_NAMES_FILE, 'r') as f:
                actors = [line.strip() for line in f.readlines() if line.strip()]
        else:
            # Fallback to label_classes if file doesn't exist
            actors = sorted(label_classes.tolist())
        
        # Format actor names (replace underscores with spaces)
        formatted_actors = [actor.replace('_', ' ') for actor in actors]
        return formatted_actors
    
    except Exception as e:
        print(f"Error loading actor names: {e}")
        return []

def filter_actors(search_term, all_actors):
    """Filter actors based on search term and return formatted HTML"""
    if not search_term:
        filtered_actors = all_actors
    else:
        search_lower = search_term.lower()
        filtered_actors = [actor for actor in all_actors if search_lower in actor.lower()]
    
    # Create sophisticated card-based layout
    html = f'''
    <style>
        .actor-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 12px;
            max-height: 500px;
            overflow-y: auto;
            padding: 20px;
            background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
            border-radius: 12px;
        }}
        
        .actor-card {{
            background: white;
            padding: 12px 16px;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            transition: all 0.3s ease;
            cursor: pointer;
            border-left: 4px solid #667eea;
        }}
        
        .actor-card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 4px 16px rgba(102, 126, 234, 0.4);
            border-left-color: #764ba2;
        }}
        
        .actor-name {{
            font-size: 14px;
            font-weight: 600;
            color: #2d3748;
            margin: 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        
        .actor-icon {{
            font-size: 16px;
        }}
        
        .actor-count {{
            text-align: center;
            padding: 15px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 10px;
            font-size: 18px;
            font-weight: bold;
            margin-bottom: 15px;
            box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
        }}
        
        .no-results {{
            text-align: center;
            padding: 40px;
            color: #718096;
            font-size: 16px;
        }}
        
        /* Custom scrollbar */
        .actor-grid::-webkit-scrollbar {{
            width: 8px;
        }}
        
        .actor-grid::-webkit-scrollbar-track {{
            background: #f1f1f1;
            border-radius: 10px;
        }}
        
        .actor-grid::-webkit-scrollbar-thumb {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border-radius: 10px;
        }}
        
        .actor-grid::-webkit-scrollbar-thumb:hover {{
            background: linear-gradient(135deg, #764ba2 0%, #667eea 100%);
        }}
    </style>
    
    <div class="actor-count">
        🎭 Showing {len(filtered_actors)} of {len(all_actors)} Celebrity Actress
    </div>
    '''
    
    if filtered_actors:
        html += '<div class="actor-grid">'
        # Add actor cards
        for actor in filtered_actors:
            html += f'''
            <div class="actor-card">
                <p class="actor-name">
                    <span class="actor-icon">⭐</span>
                    <span>{actor}</span>
                </p>
            </div>
            '''
        html += '</div>'
    else:
        html += '<div class="no-results">🔍 No actress found matching your search</div>'
    
    return html

def predict_actor(image):
    """Main prediction function"""
    if image is None:
        return None, "Please upload an image!", None
    
    try:
        # Convert PIL Image to numpy array
        if isinstance(image, Image.Image):
            img = np.array(image)
        else:
            img = image
        
        # Ensure RGB format
        if len(img.shape) == 2:  # Grayscale
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:  # RGBA
            img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)
        
        # Normalize and resize
        img_normalized = (img / 255.).astype(np.float32)
        img_resized = cv2.resize(img_normalized, dsize=(224, 224))
        
        # Extract features using VGG Face
        embedding = vgg_face_descriptor.predict(np.expand_dims(img_resized, axis=0), verbose=0)[0]
        
        # Scale the embedding
        embedding_scaled = scaler.transform(embedding.reshape(1, -1))
        
        # Make prediction
        if USE_ENSEMBLE and models is not None:
            predictions = []
            for m in models:
                pred = m.predict(embedding_scaled, verbose=0)
                predictions.append(pred)
            
            weighted_prediction = np.zeros_like(predictions[0])
            for i, pred in enumerate(predictions):
                weighted_prediction += pred * ensemble_weights[i]
            
            prediction_probs = weighted_prediction[0]
        else:
            prediction_probs = model.predict(embedding_scaled, verbose=0)[0]
        
        # Get top K predictions
        top_k_indices = np.argsort(prediction_probs)[-TOP_K:][::-1]
        top_k_probs = prediction_probs[top_k_indices]
        top_k_names = label_classes[top_k_indices]
        
        # Get the best prediction
        predicted_class_idx = np.argmax(prediction_probs)
        predicted_actor = label_classes[predicted_class_idx]
        confidence = prediction_probs[predicted_class_idx] * 100
        
        # Create results dictionary for Gradio Label component
        results = {name: float(prob) for name, prob in zip(top_k_names, top_k_probs)}
        
        # Create detailed text output
        output_text = f"""
## 🎬 Prediction Results

### Main Prediction:
**{predicted_actor}**  
Confidence: **{confidence:.2f}%**

### Top {TOP_K} Predictions:
"""
        for i, (name, prob) in enumerate(zip(top_k_names, top_k_probs), 1):
            medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉" if i == 3 else f"{i}."
            output_text += f"{medal} **{name}**: {prob*100:.2f}%\n"
        
        output_text += f"\n*Method: {'Ensemble' if USE_ENSEMBLE and models is not None else 'Single Model'}*"
        
        # Create visualization
        fig = create_visualization(img, predicted_actor, confidence, top_k_names, top_k_probs)
        
        return fig, output_text, results
    
    except Exception as e:
        error_msg = f"❌ Error during prediction: {str(e)}"
        print(error_msg)
        import traceback
        traceback.print_exc()
        return None, error_msg, None

def create_visualization(img, predicted_actor, confidence, top_k_names, top_k_probs):
    """Create visualization figure"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Display the test image
    ax1.imshow(img)
    ax1.set_title(f"Uploaded Image\n\nPredicted: {predicted_actor}\nConfidence: {confidence:.2f}%", 
                  fontsize=13, fontweight='bold', color='darkgreen', pad=15)
    ax1.axis('off')
    
    # Display top predictions as bar chart
    y_pos = np.arange(len(top_k_names))
    colors = ['#2ecc71' if i == 0 else '#3498db' for i in range(len(top_k_names))]
    
    bars = ax2.barh(y_pos, top_k_probs * 100, color=colors, alpha=0.8, edgecolor='black', linewidth=1.2)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(top_k_names, fontsize=10)
    ax2.set_xlabel('Confidence (%)', fontsize=11, fontweight='bold')
    ax2.set_title(f'Top {TOP_K} Predictions', fontsize=13, fontweight='bold', pad=15)
    ax2.set_xlim(0, 100)
    ax2.invert_yaxis()
    ax2.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Add percentage labels on bars
    for bar, prob in zip(bars, top_k_probs):
        width = bar.get_width()
        ax2.text(width + 1, bar.get_y() + bar.get_height()/2, 
                f'{prob*100:.2f}%', 
                va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    return fig

def create_gradio_interface():
    """Create and configure Gradio interface"""
    
    # Custom CSS
    custom_css = """
    .gradio-container {
        font-family: 'Arial', sans-serif;
    }
    .main-header {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    """
    
    # Load actor names
    all_actors = load_actor_names()
    
    with gr.Blocks(css=custom_css, theme=gr.themes.Ocean()) as demo:
        # Header
        gr.HTML("""
            <div class="main-header">
                <h1>🎬 DEEPFACE-TRINITY FACE RECOGNITION SYSTEM (FACESCRUB-ACTRESS)</h1>
                <p style='font-size: 18px; margin: 10px 0 0 0;'>Upload a photo to identify the celebrity actress</p>
            </div>
        """)
        
        # Store all actors in state
        actors_state = gr.State(all_actors)
        
        with gr.Row():
            with gr.Column(scale=1):
                # Input section
                gr.Markdown("### 📤 Upload Image")
                input_image = gr.Image(
                    type="pil", 
                    label="Upload Actress Photo",
                    height=400
                )
                
                with gr.Row():
                    predict_btn = gr.Button("🔍 Recognize Actress", variant="primary", size="lg")
                    clear_btn = gr.ClearButton(components=[input_image], value="🗑️ Clear", size="lg")
                
                # Actor list accordion with search
                with gr.Accordion("📋 Available Actresses for Recognition", open=False):
                    gr.Markdown("### Search Actresses")
                    search_box = gr.Textbox(
                        placeholder="🔍 Type to search for an actress...",
                        show_label=False,
                        container=False
                    )
                    actor_display = gr.HTML(filter_actors("", all_actors))
            
            with gr.Column(scale=1):
                # Output section
                gr.Markdown("### 📊 Prediction Results")
                
                output_plot = gr.Plot(label="Visualization")
                output_text = gr.Markdown(label="Detailed Results")
                output_labels = gr.Label(num_top_classes=TOP_K, label="Top Predictions")
        
        # Info section
        with gr.Accordion("ℹ️ How to Use", open=False):
            gr.Markdown("""
            ### Instructions:
            1. **Upload an Image**: Click on the upload area or drag & drop an actress's photo
            2. **Click Recognize**: Press the "Recognize Actress" button to identify the celebrity
            3. **View Results**: See the predicted actress name with confidence scores
            4. **Search Actresses**: Use the search box in the accordion to find specific celebrities
            
            ### Tips:
            - Use clear, front-facing photos for best results
            - Ensure good lighting in the image
            - The system works best with solo portraits
            - Supported formats: JPG, JPEG, PNG
            
            ### Model Information:
            - **Architecture**: VGG Face (Deep Convolutional Neural Network)
            - **Prediction Method**: """ + ("Ensemble (3 models)" if USE_ENSEMBLE else "Single Model") + """
            - **Top Predictions Shown**: """ + str(TOP_K) + """
            """)
        
        # Connect the predict button
        predict_btn.click(
            fn=predict_actor,
            inputs=[input_image],
            outputs=[output_plot, output_text, output_labels]
        )
        
        # Connect the search box to filter actors
        search_box.change(
            fn=filter_actors,
            inputs=[search_box, actors_state],
            outputs=[actor_display]
        )
        
        # Add examples section
        gr.Markdown("### 📸 Example Usage")
        gr.Markdown("*Upload your own image or use the camera to test the recognition system*")
    
    return demo

# Main execution
if __name__ == "__main__":
    print("="*60)
    print("ACTRESS FACE RECOGNITION - GRADIO APP")
    print("="*60)
    
    # Load all models
    try:
        load_models()
        print("✓ All models loaded successfully!")
    except Exception as e:
        print(f"✗ Error loading models: {e}")
        print("Please ensure all model files are in the correct paths.")
        exit(1)
    
    # Create and launch the interface
    demo = create_gradio_interface()
    
    print("\n" + "="*60)
    print("Starting Gradio Interface...")
    print("="*60)
    
    # Launch the app
    demo.launch(
        share=True
    )