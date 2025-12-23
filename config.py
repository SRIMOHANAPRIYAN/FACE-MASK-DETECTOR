import os
from pathlib import Path
import cv2

# ============================================
# DATASET CONFIGURATION
# ============================================
DATASET_CONFIG = {
    'base_path': './dataset',
    'train_ratio': 0.8,
    'validation_ratio': 0.2,
    'image_formats': ['.jpg', '.jpeg', '.png'],
    'required_categories': ['with_mask', 'without_mask']
}

# ============================================
# MODEL CONFIGURATION
# ============================================
MODEL_CONFIG = {
    'model_path': './mask_detector_model.h5',
    'model_name': 'Face_Mask_Detector_v1',
    'input_shape': (224, 224, 3),
    'class_labels': {
        0: 'with_mask',
        1: 'without_mask'
    },
    'class_names': {
        0: 'FACE MASK IS DETECTED',
        1: "FACE MASK ISN'T DETECTED"
    }
}

# ============================================
# TRAINING CONFIGURATION
# ============================================
TRAINING_CONFIG = {
    'img_size': 224,
    'batch_size': 32,
    'epochs': 20,
    'learning_rate': 0.001,
    'optimizer': 'adam',
    'loss_function': 'categorical_crossentropy',
    'metrics': ['accuracy', 'precision', 'recall'],
    'validation_split': 0.2,
    'early_stopping_patience': 3,
    
    # Data augmentation
    'augmentation': {
        'rotation_range': 20,
        'width_shift_range': 0.2,
        'height_shift_range': 0.2,
        'shear_range': 0.2,
        'zoom_range': 0.2,
        'horizontal_flip': True,
        'fill_mode': 'nearest'
    }
}

# ============================================
# FACE DETECTION CONFIGURATION
# ============================================
FACE_DETECTION_CONFIG = {
    'cascade_path': os.path.join(
        os.path.dirname(cv2.__file__),
        'data',
        'haarcascade_frontalface_default.xml'
    ),
    'scale_factor': 1.1,        # Image pyramid reduction ratio
    'min_neighbors': 5,         # Detection quality threshold
    'min_face_size': (30, 30),  # Minimum face dimensions
    'max_face_size': None       # Maximum face dimensions (None = no limit)
}

# ============================================
# LIVE DETECTION CONFIGURATION
# ============================================
DETECTION_CONFIG = {
    'confidence_threshold': 0.7,
    'frame_width': 1920,
    'frame_height': 1080,
    'fps': 30,
    'show_fps': True,
    'show_frame_count': True,
    'show_face_count': True,
    
    # Color configuration (BGR format)
    'colors': {
        'with_mask': (0, 255, 0),      # Green
        'without_mask': (0, 0, 255),   # Red
        'text_bg': (0, 0, 0),          # Black
    },
    
    # Text configuration
    'font': cv2.FONT_HERSHEY_SIMPLEX,
    'font_scale': 0.6,
    'font_thickness': 2,
    'text_color_mask': (0, 0, 0),     # Black for green box
    'text_color_no_mask': (255, 255, 255),  # White for red box
    
    # Rectangle configuration
    'rect_thickness': 3,
    'rect_type': cv2.LINE_AA,
    
    # Recording configuration
    'record_codec': 'mp4v',
    'record_quality': 80
}

# ============================================
# PERFORMANCE CONFIGURATION
# ============================================
PERFORMANCE_CONFIG = {
    'use_gpu': True,
    'gpu_memory_fraction': 0.3,
    'num_threads': 4,
    'skip_frames': 1,  # Process every Nth frame (1 = all frames)
    'max_fps': 30,
    'enable_profiling': False
}

# ============================================
# LOGGING & MONITORING
# ============================================
LOGGING_CONFIG = {
    'log_file': './detection_log.txt',
    'log_predictions': True,
    'log_errors': True,
    'verbose': True,
    'save_detections_db': False,
    'db_path': './detections.db'
}

# ============================================
# OUTPUT CONFIGURATION
# ============================================
OUTPUT_CONFIG = {
    'save_frames': True,
    'save_frames_dir': './saved_frames',
    'save_video': True,
    'video_output': './mask_detection_video.mp4',
    'save_stats': True,
    'stats_output': './detection_stats.json',
    'history_plot': './training_history.png'
}

# ============================================
# ADVANCED DETECTION TWEAKS
# ============================================
ADVANCED_CONFIG = {
    # Multi-scale detection
    'enable_multi_scale': True,
    'scale_list': [0.5, 0.75, 1.0, 1.25, 1.5],
    
    # Face filtering
    'min_face_confidence': 0.7,
    'use_adaptive_threshold': True,
    
    # Post-processing
    'apply_morphological_ops': True,
    'apply_noise_reduction': True,
    'apply_histogram_equalization': False,
    
    # Tracking (if multiple frames)
    'enable_tracking': False,
    'track_id_enabled': False
}

# ============================================
# VALIDATION & TESTING
# ============================================
VALIDATION_CONFIG = {
    'test_on_validation_set': True,
    'generate_confusion_matrix': True,
    'generate_roc_curve': True,
    'test_threshold': 0.5,
    'report_format': 'detailed'  # 'brief' or 'detailed'
}

# ============================================
# EXPERIMENT TRACKING
# ============================================
EXPERIMENT_CONFIG = {
    'enable_mlflow': False,  # Set to True for MLflow tracking
    'mlflow_uri': 'http://127.0.0.1:5000',
    'experiment_name': 'Face_Mask_Detection',
    'track_hyperparameters': True,
    'track_metrics': True,
    'track_model': True
}

# ============================================
# UTILITY FUNCTIONS
# ============================================

def get_class_name(class_idx):
    """Get display name for class"""
    return MODEL_CONFIG['class_names'].get(class_idx, 'Unknown')

def get_color(class_idx):
    """Get color for bounding box"""
    class_label = MODEL_CONFIG['class_labels'][class_idx]
    return DETECTION_CONFIG['colors'].get(class_label, (255, 255, 255))

def get_text_color(class_idx):
    """Get text color based on class"""
    if class_idx == 0:
        return DETECTION_CONFIG['text_color_mask']
    else:
        return DETECTION_CONFIG['text_color_no_mask']

def validate_config():
    """Validate configuration"""
    errors = []
    
    if not os.path.exists(DATASET_CONFIG['base_path']):
        errors.append(f"Dataset path not found: {DATASET_CONFIG['base_path']}")
    
    if TRAINING_CONFIG['batch_size'] <= 0:
        errors.append("Batch size must be positive")
    
    if DETECTION_CONFIG['confidence_threshold'] < 0 or DETECTION_CONFIG['confidence_threshold'] > 1:
        errors.append("Confidence threshold must be between 0 and 1")
    
    return errors if errors else True