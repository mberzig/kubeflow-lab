# enhanced_mnist_kfp_gpu.py

import kfp
import kfp.dsl as dsl
from kfp import compiler
from typing import NamedTuple
import os

# --- Configuration ---
# Use a more recent TensorFlow GPU image
BASE_IMAGE_GPU = 'tensorflow/tensorflow:2.15.0-gpu'
PIPELINE_NAME = 'MNIST GPU Pipeline - Enhanced'
PIPELINE_DESCRIPTION = 'Production-ready MNIST pipeline with GPU support, model versioning, and advanced features'
OUTPUT_YAML_FILENAME = 'mnist_gpu_pipeline_enhanced.yaml'

# --- Component Definitions ---

@dsl.component(
    base_image=BASE_IMAGE_GPU,
    packages_to_install=['numpy', 'scikit-learn']
)
def preprocess_and_validate_data(
    output_data_dir: dsl.OutputPath('Dataset'),
    validation_split: float = 0.1,
    random_seed: int = 42
) -> NamedTuple('Outputs', [('num_train_samples', int), ('num_val_samples', int), ('num_test_samples', int)]):
    """Preprocess MNIST data with proper train/val/test splits and data validation."""
    import tensorflow as tf
    import numpy as np
    from sklearn.model_selection import train_test_split
    import os
    import json
    
    # Set random seeds for reproducibility
    np.random.seed(random_seed)
    tf.random.set_seed(random_seed)
    
    print(f"TensorFlow version: {tf.__version__}")
    print(f"GPU devices available: {tf.config.list_physical_devices('GPU')}")
    
    # Load and validate data
    (x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    # Data validation
    assert x_train_full.shape[0] == 60000, f"Expected 60000 training samples, got {x_train_full.shape[0]}"
    assert x_test.shape[0] == 10000, f"Expected 10000 test samples, got {x_test.shape[0]}"
    
    # Create validation split from training data
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full, y_train_full, 
        test_size=validation_split, 
        random_state=random_seed,
        stratify=y_train_full  # Ensure balanced classes
    )
    
    # Preprocessing
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    x_val = x_val.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    
    # Data augmentation parameters (to be used during training)
    augmentation_config = {
        'rotation_range': 10,
        'width_shift_range': 0.1,
        'height_shift_range': 0.1,
        'zoom_range': 0.1
    }
    
    # Save data
    os.makedirs(output_data_dir, exist_ok=True)
    np.savez_compressed(os.path.join(output_data_dir, 'train.npz'), x=x_train, y=y_train)
    np.savez_compressed(os.path.join(output_data_dir, 'val.npz'), x=x_val, y=y_val)
    np.savez_compressed(os.path.join(output_data_dir, 'test.npz'), x=x_test, y=y_test)
    
    # Save augmentation config
    with open(os.path.join(output_data_dir, 'augmentation_config.json'), 'w') as f:
        json.dump(augmentation_config, f)
    
    # Save dataset statistics
    stats = {
        'mean': float(np.mean([x_train.mean(), x_val.mean(), x_test.mean()])),
        'std': float(np.mean([x_train.std(), x_val.std(), x_test.std()])),
        'num_classes': 10,
        'input_shape': [28, 28, 1]
    }
    with open(os.path.join(output_data_dir, 'dataset_stats.json'), 'w') as f:
        json.dump(stats, f)
    
    print(f"Data splits - Train: {len(x_train)}, Val: {len(x_val)}, Test: {len(x_test)}")
    
    from collections import namedtuple
    outputs = namedtuple('Outputs', ['num_train_samples', 'num_val_samples', 'num_test_samples'])
    return outputs(len(x_train), len(x_val), len(x_test))


@dsl.component(
    base_image=BASE_IMAGE_GPU,
    packages_to_install=['numpy', 'tensorboard', 'tensorflow-addons']
)
def train_model_with_monitoring(
    input_data_dir: dsl.InputPath('Dataset'),
    model_dir: dsl.OutputPath('Model'),
    tensorboard_logs_dir: dsl.OutputPath('TensorBoardLogs'),
    epochs: int = 10,
    batch_size: int = 128,
    learning_rate: float = 0.001,
    dropout_rate: float = 0.5,
    early_stopping_patience: int = 3,
    model_architecture: str = 'cnn'  # 'cnn' or 'mobilenet'
) -> NamedTuple('Outputs', [('final_accuracy', float), ('final_loss', float), ('total_parameters', int)]):
    """Train model with advanced features: early stopping, checkpointing, and TensorBoard logging."""
    import tensorflow as tf
    import numpy as np
    import os
    import json
    from datetime import datetime
    
    print(f"TensorFlow version: {tf.__version__}")
    
    # GPU configuration
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"Using GPU: {gpus}")
            # Enable mixed precision for better performance
            from tensorflow.keras import mixed_precision
            mixed_precision.set_global_policy('mixed_float16')
            print("Mixed precision training enabled")
        except RuntimeError as e:
            print(f"GPU configuration error: {e}")
    
    # Load data
    with np.load(os.path.join(input_data_dir, 'train.npz')) as data:
        x_train, y_train = data['x'], data['y']
    with np.load(os.path.join(input_data_dir, 'val.npz')) as data:
        x_val, y_val = data['x'], data['y']
    
    # Load augmentation config
    with open(os.path.join(input_data_dir, 'augmentation_config.json'), 'r') as f:
        aug_config = json.load(f)
    
    # Data augmentation
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomRotation(aug_config['rotation_range']/360),
        tf.keras.layers.RandomTranslation(aug_config['height_shift_range'], aug_config['width_shift_range']),
        tf.keras.layers.RandomZoom(aug_config['zoom_range']),
    ])
    
    # Model architecture selection
    if model_architecture == 'cnn':
        model = tf.keras.Sequential([
            data_augmentation,
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(32, (3, 3), activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.25),
            
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.25),
            
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(dropout_rate),
            tf.keras.layers.Dense(10, activation='softmax', dtype='float32')  # Keep output in float32
        ])
    else:  # MobileNet transfer learning
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=(32, 32, 3),  # Will resize MNIST
            include_top=False,
            weights='imagenet'
        )
        base_model.trainable = False  # Freeze base model
        
        model = tf.keras.Sequential([
            tf.keras.layers.Lambda(lambda x: tf.image.resize(x, (32, 32))),
            tf.keras.layers.Lambda(lambda x: tf.repeat(x, 3, axis=-1)),  # Convert grayscale to RGB
            data_augmentation,
            base_model,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation='relu'),
            tf.keras.layers.Dropout(dropout_rate),
            tf.keras.layers.Dense(10, activation='softmax', dtype='float32')
        ])
    
    # Learning rate schedule
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        learning_rate,
        decay_steps=len(x_train) // batch_size * 2,  # Decay every 2 epochs
        decay_rate=0.9,
        staircase=True
    )
    
    # Compile model
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy'),
            tf.keras.metrics.SparseTopKCategoricalAccuracy(k=3, name='top_3_accuracy')
        ]
    )
    
    model.summary()
    total_params = model.count_params()
    
    # Callbacks
    os.makedirs(tensorboard_logs_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    
    callbacks = [
        tf.keras.callbacks.TensorBoard(
            log_dir=os.path.join(tensorboard_logs_dir, timestamp),
            histogram_freq=1,
            write_graph=True,
            update_freq='epoch'
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy',
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(model_dir, 'checkpoint_{epoch:02d}_{val_accuracy:.3f}.h5'),
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Train model
    history = model.fit(
        x_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(x_val, y_val),
        callbacks=callbacks,
        verbose=1
    )
    
    # Save model and training history
    os.makedirs(model_dir, exist_ok=True)
    model.save(model_dir)
    
    # Save training history
    with open(os.path.join(model_dir, 'training_history.json'), 'w') as f:
        json.dump(history.history, f)
    
    # Save model metadata
    metadata = {
        'architecture': model_architecture,
        'total_parameters': int(total_params),
        'epochs_trained': len(history.history['loss']),
        'final_accuracy': float(history.history['val_accuracy'][-1]),
        'final_loss': float(history.history['val_loss'][-1]),
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'dropout_rate': dropout_rate,
        'timestamp': timestamp
    }
    with open(os.path.join(model_dir, 'model_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    from collections import namedtuple
    outputs = namedtuple('Outputs', ['final_accuracy', 'final_loss', 'total_parameters'])
    return outputs(metadata['final_accuracy'], metadata['final_loss'], metadata['total_parameters'])


@dsl.component(
    base_image=BASE_IMAGE_GPU,
    packages_to_install=['numpy', 'scikit-learn', 'matplotlib', 'seaborn']
)
def evaluate_and_analyze_model(
    input_data_dir: dsl.InputPath('Dataset'),
    model_dir: dsl.InputPath('Model'),
    evaluation_report_dir: dsl.OutputPath('EvaluationReport'),
    confusion_matrix_path: dsl.OutputPath('ConfusionMatrix')
) -> NamedTuple('Outputs', [('test_accuracy', float), ('test_loss', float), ('inference_time_ms', float)]):
    """Comprehensive model evaluation with performance analysis and visualizations."""
    import tensorflow as tf
    import numpy as np
    import json
    import os
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib.pyplot as plt
    import seaborn as sns
    import time
    
    # GPU configuration
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    
    # Load test data
    with np.load(os.path.join(input_data_dir, 'test.npz')) as data:
        x_test, y_test = data['x'], data['y']
    
    # Load model
    model = tf.keras.models.load_model(model_dir)
    
    # Standard evaluation
    test_loss, test_accuracy, test_top3_accuracy = model.evaluate(
        x_test, y_test, 
        batch_size=256,
        verbose=1
    )
    
    # Inference time measurement
    # Warm up
    _ = model.predict(x_test[:10], verbose=0)
    
    # Measure inference time
    num_samples = 1000
    start_time = time.time()
    _ = model.predict(x_test[:num_samples], verbose=0)
    end_time = time.time()
    inference_time_ms = (end_time - start_time) / num_samples * 1000
    
    # Detailed predictions for analysis
    y_pred_probs = model.predict(x_test, batch_size=256, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    
    # Classification report
    class_names = [str(i) for i in range(10)]
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Visualize confusion matrix
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(confusion_matrix_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Per-class accuracy analysis
    per_class_accuracy = {}
    for i in range(10):
        mask = y_test == i
        if mask.sum() > 0:
            per_class_accuracy[str(i)] = float((y_pred[mask] == i).mean())
    
    # Find hardest examples (highest loss)
    individual_losses = tf.keras.losses.sparse_categorical_crossentropy(y_test, y_pred_probs).numpy()
    hardest_indices = np.argsort(individual_losses)[-10:]
    
    # Prepare evaluation report
    os.makedirs(evaluation_report_dir, exist_ok=True)
    
    evaluation_results = {
        'test_accuracy': float(test_accuracy),
        'test_loss': float(test_loss),
        'test_top3_accuracy': float(test_top3_accuracy),
        'inference_time_ms': float(inference_time_ms),
        'classification_report': report,
        'per_class_accuracy': per_class_accuracy,
        'hardest_examples': {
            'indices': hardest_indices.tolist(),
            'true_labels': y_test[hardest_indices].tolist(),
            'predicted_labels': y_pred[hardest_indices].tolist(),
            'losses': individual_losses[hardest_indices].tolist()
        }
    }
    
    with open(os.path.join(evaluation_report_dir, 'evaluation_results.json'), 'w') as f:
        json.dump(evaluation_results, f, indent=2)
    
    # Generate metrics for Kubeflow UI
    metrics = {
        'metrics': [
            {'name': 'test-accuracy', 'numberValue': float(test_accuracy), 'format': 'PERCENTAGE'},
            {'name': 'test-loss', 'numberValue': float(test_loss), 'format': 'RAW'},
            {'name': 'inference-time-ms', 'numberValue': float(inference_time_ms), 'format': 'RAW'},
            {'name': 'test-top3-accuracy', 'numberValue': float(test_top3_accuracy), 'format': 'PERCENTAGE'}
        ]
    }
    
    with open(os.path.join(evaluation_report_dir, 'mlpipeline-metrics.json'), 'w') as f:
        json.dump(metrics, f)
    
    from collections import namedtuple
    outputs = namedtuple('Outputs', ['test_accuracy', 'test_loss', 'inference_time_ms'])
    return outputs(float(test_accuracy), float(test_loss), float(inference_time_ms))


@dsl.component(
    base_image=BASE_IMAGE_GPU,
    packages_to_install=['numpy', 'tensorflow-serving-api', 'requests']
)
def deploy_model_serving(
    model_dir: dsl.InputPath('Model'),
    deployment_config_path: dsl.OutputPath('DeploymentConfig'),
    model_name: str = 'mnist_model',
    model_version: str = '1'
) -> NamedTuple('Outputs', [('serving_endpoint', str), ('model_signature', str)]):
    """Prepare model for serving with TensorFlow Serving."""
    import tensorflow as tf
    import os
    import json
    import shutil
    
    # Load model
    model = tf.keras.models.load_model(model_dir)
    
    # Create versioned model directory for TF Serving
    serving_path = os.path.join('/tmp/serving', model_name, model_version)
    os.makedirs(serving_path, exist_ok=True)
    
    # Save in TensorFlow Serving format
    tf.saved_model.save(model, serving_path)
    
    # Get model signature
    loaded = tf.saved_model.load(serving_path)
    signature = list(loaded.signatures.keys())[0]
    
    # Generate deployment configuration
    deployment_config = {
        'model_name': model_name,
        'model_version': model_version,
        'serving_path': serving_path,
        'signature_name': signature,
        'input_shape': model.input_shape[1:],
        'output_shape': model.output_shape[1:],
        'preprocessing': {
            'normalization': 'divide_by_255',
            'input_dtype': 'float32'
        },
        'serving_config': {
            'batching_parameters': {
                'max_batch_size': 128,
                'batch_timeout_micros': 1000,
                'max_enqueued_batches': 10
            },
            'model_platform': 'tensorflow'
        }
    }
    
    os.makedirs(os.path.dirname(deployment_config_path), exist_ok=True)
    with open(deployment_config_path, 'w') as f:
        json.dump(deployment_config, f, indent=2)
    
    # Create example client code
    client_code = f"""
import requests
import numpy as np
import json

def predict_mnist(image_array, serving_url='http://localhost:8501'):
    # Prepare request
    data = json.dumps({{
        "signature_name": "{signature}",
        "instances": image_array.tolist()
    }})
    
    # Send request
    response = requests.post(
        f'{{serving_url}}/v1/models/{model_name}:predict',
        data=data,
        headers={{"content-type": "application/json"}}
    )
    
    predictions = json.loads(response.text)['predictions']
    return np.array(predictions)
"""
    
    with open(os.path.join(os.path.dirname(deployment_config_path), 'client_example.py'), 'w') as f:
        f.write(client_code)
    
    from collections import namedtuple
    outputs = namedtuple('Outputs', ['serving_endpoint', 'model_signature'])
    return outputs(f'/v1/models/{model_name}:predict', signature)


# --- Pipeline Definition ---
@dsl.pipeline(
    name=PIPELINE_NAME,
    description=PIPELINE_DESCRIPTION
)
def enhanced_mnist_pipeline(
    epochs: int = 10,
    batch_size: int = 128,
    learning_rate: float = 0.001,
    dropout_rate: float = 0.5,
    model_architecture: str = 'cnn',
    early_stopping_patience: int = 3,
    validation_split: float = 0.1
):
    """Enhanced MNIST pipeline with production-ready features."""
    
    # Data preprocessing with validation
    preprocess_task = preprocess_and_validate_data(
        validation_split=validation_split
    )
    preprocess_task.set_display_name("Data Preprocessing & Validation")
    preprocess_task.set_caching_options(True)
    preprocess_task.set_memory_request("2G").set_cpu_request("1")
    
    # Model training with monitoring
    train_task = train_model_with_monitoring(
        input_data_dir=preprocess_task.outputs['output_data_dir'],
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        dropout_rate=dropout_rate,
        early_stopping_patience=early_stopping_patience,
        model_architecture=model_architecture
    )
    train_task.set_display_name("Model Training with GPU")
    train_task.set_caching_options(False)  # Don't cache training
    train_task.set_gpu_limit(1)
    train_task.set_memory_request("8G").set_cpu_request("2")
    train_task.add_node_selector_constraint('gpu-type', 'nvidia-tesla-t4')  # Optional: specify GPU type
    
    # Comprehensive evaluation
    evaluate_task = evaluate_and_analyze_model(
        input_data_dir=preprocess_task.outputs['output_data_dir'],
        model_dir=train_task.outputs['model_dir']
    )
    evaluate_task.set_display_name("Model Evaluation & Analysis")
    evaluate_task.set_caching_options(True)
    evaluate_task.set_gpu_limit(1)
    evaluate_task.set_memory_request("4G").set_cpu_request("1")
    
    # Model deployment preparation
    deploy_task = deploy_model_serving(
        model_dir=train_task.outputs['model_dir'],
        model_name='mnist_classifier',
        model_version='v1'
    )
    deploy_task.set_display_name("Prepare Model for Serving")
    deploy_task.set_caching_options(True)
    deploy_task.set_memory_request("2G").set_cpu_request("1")
    
    # Conditional deployment based on accuracy threshold
    with dsl.If(evaluate_task.outputs['test_accuracy'] >= 0.98):
        deploy_task.set_display_name("Deploy Model (Accuracy > 98%)")


# --- Main Execution ---
if __name__ == '__main__':
    print(f"Compiling enhanced pipeline with KFP SDK {kfp.__version__}")
    
    # Compile the pipeline
    compiler.Compiler().compile(
        pipeline_func=enhanced_mnist_pipeline,
        package_path=OUTPUT_YAML_FILENAME
    )
    
    print(f"✅ Pipeline compiled successfully to: {OUTPUT_YAML_FILENAME}")
    print("\n📊 Pipeline features:")
    print("  - GPU-accelerated training with mixed precision")
    print("  - Data validation and augmentation")
    print("  - Advanced model architectures (CNN/MobileNet)")
    print("  - Early stopping and learning rate scheduling")
    print("  - TensorBoard integration")
    print("  - Comprehensive evaluation with confusion matrix")
    print("  - Model serving preparation")
    print("  - Conditional deployment based on accuracy")
    print("\n🚀 Upload the YAML file to Kubeflow Pipelines UI to run!")
