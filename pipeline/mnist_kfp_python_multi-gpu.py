# mnist_kfp_multi_gpu_compiler.py

import kfp
import kfp.dsl as dsl
from kfp import compiler
import os

# --- Configuration ---
BASE_IMAGE_GPU = 'kubeflownotebookswg/jupyter-tensorflow-cuda-full:v1.10.0-rc.1' # Your CUDA-enabled image
PIPELINE_NAME_MULTI_GPU = 'TensorFlow MNIST Multi-GPU Compiled Pipeline'
PIPELINE_DESCRIPTION_MULTI_GPU = 'Trains MNIST model using MirroredStrategy on multiple GPUs. Compiled for UI upload.'
OUTPUT_YAML_FILENAME_MULTI_GPU = 'mnist_multi_gpu_pipeline_compiled.yaml'

# --- Component Definitions ---

# preprocess_data_for_gpu (Same as the single-GPU version, repeated for completeness)
@dsl.component(
    base_image=BASE_IMAGE_GPU,
    packages_to_install=['numpy']
)
def preprocess_data_for_gpu( # Renamed slightly for clarity if mixing examples
    output_data_dir: dsl.OutputPath('Dataset')
):
    import tensorflow as tf
    import numpy as np
    import os
    print(f"preprocess_data_for_gpu: TF version: {tf.__version__}")
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    os.makedirs(output_data_dir, exist_ok=True)
    np.savez(os.path.join(output_data_dir, 'train_multi_gpu.npz'), x=x_train, y=y_train)
    np.savez(os.path.join(output_data_dir, 'test_multi_gpu.npz'), x=x_test, y=y_test)
    print(f"preprocess_data_for_gpu: Processed data saved to {output_data_dir}")


# --- MODIFIED Train Model Component for Multi-GPU ---
@dsl.component(
    base_image=BASE_IMAGE_GPU,
    packages_to_install=['numpy']
)
def train_model_multi_gpu(
    input_data_dir: dsl.InputPath('Dataset'),
    model_dir: dsl.OutputPath('Model'),
    epochs: int = 5,
    batch_size: int = 256 # This will be the GLOBAL batch size
):
    import tensorflow as tf
    import numpy as np
    import os

    print(f"train_model_multi_gpu: TensorFlow version: {tf.__version__}")
    print(f"train_model_multi_gpu: Keras version: {tf.keras.__version__}")

    # --- Multi-GPU Setup using MirroredStrategy ---
    strategy = tf.distribute.MirroredStrategy()
    print(f"train_model_multi_gpu: Number of devices: {strategy.num_replicas_in_sync}")

    # Batch size per replica (GPU)
    # The batch_size parameter is the GLOBAL batch size.
    # MirroredStrategy will divide it among replicas.
    # Ensure batch_size is divisible by num_replicas_in_sync for optimal performance.
    if strategy.num_replicas_in_sync > 0 and batch_size % strategy.num_replicas_in_sync != 0:
        print(f"train_model_multi_gpu: Warning: Global batch_size {batch_size} is not evenly divisible by "
              f"number of replicas {strategy.num_replicas_in_sync}. Performance might be affected.")
    
    # Any GPU memory growth settings should ideally be done before strategy initialization
    # or TensorFlow might manage it automatically with MirroredStrategy.
    # For simplicity, we rely on the strategy's default behavior here. If OOM errors occur,
    # this might need adjustment, though it's harder to control per GPU within the strategy.
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"train_model_multi_gpu: TensorFlow sees {len(gpus)} physical GPUs: {gpus}")
    else:
        print("train_model_multi_gpu: !!! No physical GPUs detected by TensorFlow. MirroredStrategy might not work as expected. !!!")


    print(f"train_model_multi_gpu: Loading training data from {os.path.join(input_data_dir, 'train_multi_gpu.npz')}")
    with np.load(os.path.join(input_data_dir, 'train_multi_gpu.npz')) as data:
        x_train, y_train = data['x'], data['y']

    # Create and compile the model INSIDE the strategy scope
    with strategy.scope():
        model = tf.keras.models.Sequential([
            tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1)),
            tf.keras.layers.MaxPooling2D((2,2)),
            tf.keras.layers.Conv2D(64, (3,3), activation='relu', name="conv2d_1"),
            tf.keras.layers.MaxPooling2D((2,2), name="max_pooling2d_1"),
            tf.keras.layers.Flatten(name="flatten"),
            tf.keras.layers.Dense(64, activation='relu', name="dense"),
            tf.keras.layers.Dense(10, activation='softmax', name="dense_1") # Output layer
        ])
        model.compile(optimizer='adam',
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
    
    model.summary(print_fn=lambda x: print(f"train_model_multi_gpu: {x}"))
    
    print(f"train_model_multi_gpu: Training model for {epochs} epochs with GLOBAL batch_size {batch_size}...")
    model.fit(x_train, y_train,
              epochs=epochs,
              batch_size=batch_size, # Global batch size
              validation_split=0.1,
              verbose=2)

    # Save the model (from the chief replica, which is default behavior)
    os.makedirs(model_dir, exist_ok=True)
    print(f"train_model_multi_gpu: Exporting model in SavedModel format to {model_dir}...")
    model.export(model_dir) # Keras 3 way
    print(f"train_model_multi_gpu: Model exported to {model_dir}")


# evaluate_model_gpu (Same as the single-GPU version for evaluation, loads the multi-GPU trained model)
# It will evaluate on a single GPU (if requested) or CPU.
@dsl.component(
    base_image=BASE_IMAGE_GPU,
    packages_to_install=['numpy']
)
def evaluate_model_multi_gpu_trained( # Renamed for clarity
    input_data_dir: dsl.InputPath('Dataset'),
    model_dir: dsl.InputPath('Model'),
    metrics_path: dsl.OutputPath('Metrics')
):
    print("evaluate_model_multi_gpu_trained: component script started.")
    import tensorflow as tf
    import numpy as np
    import os
    import json

    print(f"evaluate_model_multi_gpu_trained: TF version: {tf.__version__}, Keras: {tf.keras.__version__}")
    loss_val, accuracy_val = -1.0, 0.0

    gpus_eval = tf.config.list_physical_devices('GPU')
    if gpus_eval:
        try: 
            for gpu_eval in gpus_eval: tf.config.experimental.set_memory_growth(gpu_eval, True)
            print(f"evaluate_model_multi_gpu_trained: Using GPU for eval: {gpus_eval[0].name if gpus_eval else 'None listed'}")
        except RuntimeError as e: print(f"evaluate_model_multi_gpu_trained: Error GPU memory growth for eval: {e}")
    else: print("evaluate_model_multi_gpu_trained: No GPU found for eval. Evaluating on CPU.")
    
    try:
        with np.load(os.path.join(input_data_dir, 'test_multi_gpu.npz')) as data:
            x_test, y_test = data['x'], data['y']

        loaded_layer = tf.keras.layers.TFSMLayer(model_dir, call_endpoint='serving_default')
        model = tf.keras.Sequential([loaded_layer])

        if x_test.shape[0] > 0:
            _ = model(x_test[0:1]) # Build
            predictions_output = model.predict(x_test, batch_size=128, verbose=1)
            if isinstance(predictions_output, dict):
                if 'dense_1' in predictions_output: y_pred_probs = predictions_output['dense_1']
                elif 'output_0' in predictions_output: y_pred_probs = predictions_output['output_0']
                elif len(predictions_output.keys()) == 1: y_pred_probs = predictions_output[list(predictions_output.keys())[0]]
                else: raise ValueError(f"eval: Cannot find output in dict: {predictions_output.keys()}")
            else: y_pred_probs = predictions_output
            y_pred_probs = np.array(y_pred_probs)
            scc_loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
            loss_val = scc_loss_fn(y_test, y_pred_probs).numpy()
            scc_accuracy_metric = tf.keras.metrics.SparseCategoricalAccuracy()
            scc_accuracy_metric.update_state(y_test, y_pred_probs)
            accuracy_val = scc_accuracy_metric.result().numpy()
            print(f"evaluate_model_multi_gpu_trained: Manual Test Loss: {loss_val}, Accuracy: {accuracy_val}")
        
        metrics = {'metrics': [{'name': 'accuracy-multi-gpu-train', 'numberValue': float(accuracy_val), 'format': "PERCENTAGE"},
                               {'name': 'loss-multi-gpu-train', 'numberValue': float(loss_val), 'format': "RAW"}]}
        with open(metrics_path, 'w') as f: json.dump(metrics, f)
        print(f"evaluate_model_multi_gpu_trained: Metrics saved to {metrics_path}")
    except Exception as e:
        print(f"evaluate_model_multi_gpu_trained: Error: {e}")
        import traceback; traceback.print_exc()
        # Save error metrics... (similar to before)
        raise e

# predict_on_sample_gpu (Same as single-GPU version, loads the multi-GPU trained model)
@dsl.component(
    base_image=BASE_IMAGE_GPU,
    packages_to_install=['numpy']
)
def predict_on_sample_multi_gpu_trained( # Renamed for clarity
    input_data_dir: dsl.InputPath('Dataset'),
    model_dir: dsl.InputPath('Model'),
    predictions_path: dsl.OutputPath('Predictions_Output'),
    sample_to_predict_index: int = 0
):
    print("predict_on_sample_multi_gpu_trained: component script started.")
    import tensorflow as tf
    import numpy as np
    import os
    import json
    # ... (rest of the predict_on_sample logic is identical to predict_on_sample_gpu)
    # ... For brevity, ensure this component is fully defined as in previous examples,
    # ... using the correct input file names ('test_multi_gpu.npz') and output keys ('dense_1').
    # --- Start of copied predict logic ---
    print(f"predict_on_sample_multi_gpu_trained: TF version: {tf.__version__}, Keras: {tf.keras.__version__}")
    print(f"predict_on_sample_multi_gpu_trained: Received sample_to_predict_index: {sample_to_predict_index}")

    gpus_pred = tf.config.list_physical_devices('GPU')
    if gpus_pred:
        try:
            for gpu_pred in gpus_pred: tf.config.experimental.set_memory_growth(gpu_pred, True)
            print(f"predict_on_sample_multi_gpu_trained: Using GPU for pred: {gpus_pred[0].name if gpus_pred else 'None listed'}")
        except RuntimeError as e: print(f"predict_on_sample_multi_gpu_trained: Error GPU memory growth for pred: {e}")
    else: print("predict_on_sample_multi_gpu_trained: No GPU found. Predicting on CPU.")

    with np.load(os.path.join(input_data_dir, 'test_multi_gpu.npz')) as data: # Use correct file
        x_test, y_test = data['x'], data['y']
    
    num_test_samples = x_test.shape[0]
    actual_index_to_use = sample_to_predict_index
    if not (0 <= actual_index_to_use < num_test_samples):
        print(f"predict_on_sample_multi_gpu_trained: Warning: Index {sample_to_predict_index} out of bounds. Using 0.")
        actual_index_to_use = 0
    print(f"predict_on_sample_multi_gpu_trained: Using actual_index_to_use: {actual_index_to_use}")

    loaded_layer = tf.keras.layers.TFSMLayer(model_dir, call_endpoint='serving_default')
    model = tf.keras.Sequential([loaded_layer])
    
    sample_image = x_test[actual_index_to_use : actual_index_to_use + 1]
    sample_label = y_test[actual_index_to_use]

    print(f"predict_on_sample_multi_gpu_trained: Predicting on sample (index {actual_index_to_use})")
    predictions_output = model.predict(sample_image, verbose=0)

    if isinstance(predictions_output, dict):
        if 'dense_1' in predictions_output: prediction_probabilities_np = predictions_output['dense_1']
        elif 'output_0' in predictions_output: prediction_probabilities_np = predictions_output['output_0']
        elif len(predictions_output.keys()) == 1: prediction_probabilities_np = predictions_output[list(predictions_output.keys())[0]]
        else: raise ValueError(f"predict: Cannot find output tensor in dict: {predictions_output.keys()}")
    else: prediction_probabilities_np = predictions_output
    
    prediction_probabilities_np = np.array(prediction_probabilities_np)
    predicted_class = np.argmax(prediction_probabilities_np[0])

    result = {
        "requested_sample_index": int(sample_to_predict_index),
        "actual_sample_index_used": int(actual_index_to_use),
        "true_label": int(sample_label),
        "predicted_label": int(predicted_class),
        "probabilities": prediction_probabilities_np[0].tolist()
    }
    print(f"predict_on_sample_multi_gpu_trained: True: {sample_label}, Predicted: {predicted_class}")
    with open(predictions_path, 'w') as f: json.dump(result, f, indent=2)
    print(f"predict_on_sample_multi_gpu_trained: Prediction result saved to {predictions_path}")
    # --- End of copied predict logic ---

# --- MODIFIED Pipeline Definition ---
@dsl.pipeline(
    name=PIPELINE_NAME_MULTI_GPU,
    description=PIPELINE_DESCRIPTION_MULTI_GPU
)
def mnist_multi_gpu_pipeline_func(
    epochs: int = 3,
    batch_size: int = 512,  # Global batch size, e.g., 256 per GPU if using 2 GPUs
    sample_to_predict_index: int = 0,
    num_gpus_for_training: int = 2 # NEW: Number of GPUs for the training step
):
    preprocess_task = preprocess_data_for_gpu() # Using the consistent naming
    preprocess_task.set_caching_options(True)
    preprocess_task.set_memory_request("1G").set_cpu_request("0.5")

    train_task = train_model_multi_gpu( # Use the multi-GPU training component
        input_data_dir=preprocess_task.outputs['output_data_dir'],
        epochs=epochs,
        batch_size=batch_size # This is the global batch size
    )
    train_task.set_caching_options(True)
    # --- CRITICAL: Request multiple GPUs for the training task ---
    train_task.set_gpu_limit(num_gpus_for_training)
    # Adjust memory/CPU based on number of GPUs and model complexity
    # More GPUs might need more host memory for data handling, etc.
    train_task.set_memory_request("8G").set_cpu_request("2") # Example for 2 GPUs

    evaluate_task = evaluate_model_multi_gpu_trained(
        input_data_dir=preprocess_task.outputs['output_data_dir'],
        model_dir=train_task.outputs['model_dir']
    )
    evaluate_task.set_caching_options(True)
    # Evaluation can run on 1 GPU or CPU
    evaluate_task.set_gpu_limit(1) # Or 0 if CPU is preferred and node has no GPUs
    evaluate_task.set_memory_request("2G").set_cpu_request("0.5")

    predict_task = predict_on_sample_multi_gpu_trained(
        input_data_dir=preprocess_task.outputs['output_data_dir'],
        model_dir=train_task.outputs['model_dir'],
        sample_to_predict_index=sample_to_predict_index
    )
    predict_task.set_caching_options(True)
    predict_task.set_memory_request("1G").set_cpu_request("0.5")
    # predict_task.set_gpu_limit(0) # Explicitly CPU for prediction if desired


# --- Main Execution: Compile the pipeline ---
if __name__ == '__main__':
    print(f"Starting KFP SDK version: {kfp.__version__}")
    print(f"Compiling Multi-GPU pipeline: {PIPELINE_NAME_MULTI_GPU}")
    print(f"Output YAML will be: {OUTPUT_YAML_FILENAME_MULTI_GPU}")

    kfp_compiler = compiler.Compiler()
    kfp_compiler.compile(
        pipeline_func=mnist_multi_gpu_pipeline_func,
        package_path=OUTPUT_YAML_FILENAME_MULTI_GPU
    )

    print(f"Multi-GPU Pipeline compiled successfully to {OUTPUT_YAML_FILENAME_MULTI_GPU}")
    print("You can now upload this YAML file to the Kubeflow Pipelines UI.")
    print("When creating a run, set 'num_gpus_for_training' (e.g., 2) and ensure your K8s nodes have them.")
    print("Adjust 'batch_size' to be a multiple of 'num_gpus_for_training' for best performance.")