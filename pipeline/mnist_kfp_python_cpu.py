# mnist_kfp_compiler.py

import kfp
import kfp.dsl as dsl
from kfp import compiler
import os

# --- Configuration ---
# BASE_IMAGE is used by components.
BASE_IMAGE = 'tensorflow/tensorflow:2.18.0' # Ensure this TF version is what you intend
                                            # Keras 3 is default with TF 2.11+
PIPELINE_NAME = 'TensorFlow MNIST Compiled Pipeline'
PIPELINE_DESCRIPTION = 'A compiled pipeline for TensorFlow MNIST classification, uploadable to KFP UI.'
OUTPUT_YAML_FILENAME = 'mnist_compiled_pipeline.yaml'

# --- Component Definitions ---

@dsl.component(
    base_image=BASE_IMAGE,
    packages_to_install=['numpy']
)
def preprocess_data(
    output_data_dir: dsl.OutputPath('Dataset')
):
    import tensorflow as tf
    import numpy as np
    import os

    print("preprocess_data: TensorFlow version:", tf.__version__)
    print("preprocess_data: NumPy version:", np.__version__)

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0

    print(f"preprocess_data: x_train shape: {x_train.shape}")
    print(f"preprocess_data: y_train shape: {y_train.shape}")

    os.makedirs(output_data_dir, exist_ok=True)
    np.savez(os.path.join(output_data_dir, 'train.npz'), x=x_train, y=y_train)
    np.savez(os.path.join(output_data_dir, 'test.npz'), x=x_test, y=y_test)

    print(f"preprocess_data: Processed data saved to {output_data_dir}")


@dsl.component(
    base_image=BASE_IMAGE,
    packages_to_install=['numpy']
)
def train_model(
    input_data_dir: dsl.InputPath('Dataset'),
    model_dir: dsl.OutputPath('Model'),
    epochs: int = 5,
    batch_size: int = 32
):
    import tensorflow as tf
    import numpy as np
    import os
    import json # For metrics, if any were saved here (not in this component)

    print(f"train_model: TensorFlow version: {tf.__version__}")
    print(f"train_model: Keras version: {tf.keras.__version__}")

    print(f"train_model: Loading training data from {input_data_dir}")
    with np.load(os.path.join(input_data_dir, 'train.npz')) as data:
        x_train = data['x']
        y_train = data['y']

    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', name="conv2d_1"),
        tf.keras.layers.MaxPooling2D((2, 2), name="max_pooling2d_1"),
        tf.keras.layers.Flatten(name="flatten"),
        tf.keras.layers.Dense(64, activation='relu', name="dense"),
        tf.keras.layers.Dense(10, activation='softmax', name="dense_1") # Output layer name
    ])

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    model.summary(print_fn=lambda x: print(f"train_model: {x}"))

    print(f"train_model: Training model for {epochs} epochs with batch_size {batch_size}...")
    model.fit(x_train, y_train, epochs=epochs, batch_size=batch_size, validation_split=0.1, verbose=2)

    os.makedirs(model_dir, exist_ok=True)
    print(f"train_model: Exporting model in SavedModel format to {model_dir}...")
    model.export(model_dir)
    print(f"train_model: Model exported to {model_dir}")


@dsl.component(
    base_image=BASE_IMAGE,
    packages_to_install=['numpy']
)
def evaluate_model(
    input_data_dir: dsl.InputPath('Dataset'),
    model_dir: dsl.InputPath('Model'),
    metrics_path: dsl.OutputPath('Metrics')
):
    print("evaluate_model: component script started.")
    import tensorflow as tf
    import numpy as np
    import os
    import json # Python's json for saving metrics

    print(f"evaluate_model: TensorFlow version: {tf.__version__}")
    print(f"evaluate_model: Keras version: {tf.keras.__version__}")

    loss_val, accuracy_val = -1.0, 0.0

    try:
        print(f"evaluate_model: Loading test data from {input_data_dir}")
        with np.load(os.path.join(input_data_dir, 'test.npz')) as data:
            x_test = data['x']
            y_test = data['y']

        print(f"evaluate_model: Loading model from SavedModel format at {model_dir} using TFSMLayer")
        loaded_layer = tf.keras.layers.TFSMLayer(model_dir, call_endpoint='serving_default')
        model = tf.keras.Sequential([loaded_layer])

        if x_test.shape[0] > 0:
            print(f"evaluate_model: Performing a dummy forward pass with input shape: {x_test[0:1].shape}")
            _ = model(x_test[0:1])
            print("evaluate_model: Dummy forward pass completed.")

            print("evaluate_model: Performing manual evaluation...")
            predictions_output = model.predict(x_test, verbose=1)

            if isinstance(predictions_output, dict):
                if 'dense_1' in predictions_output:
                    y_pred_probs = predictions_output['dense_1']
                elif 'output_0' in predictions_output:
                    y_pred_probs = predictions_output['output_0']
                elif len(predictions_output.keys()) == 1:
                    y_pred_probs = predictions_output[list(predictions_output.keys())[0]]
                else:
                    raise ValueError(f"evaluate_model: Cannot find output tensor in dict: {predictions_output.keys()}")
            else:
                y_pred_probs = predictions_output
            
            y_pred_probs = np.array(y_pred_probs)

            scc_loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
            loss_val = scc_loss_fn(y_test, y_pred_probs).numpy()
            print(f"evaluate_model: Manual Test Loss: {loss_val}")

            scc_accuracy_metric = tf.keras.metrics.SparseCategoricalAccuracy()
            scc_accuracy_metric.update_state(y_test, y_pred_probs)
            accuracy_val = scc_accuracy_metric.result().numpy()
            print(f"evaluate_model: Manual Test Accuracy: {accuracy_val}")
        else:
            print("evaluate_model: x_test is empty, skipping evaluation.")

        metrics = {'metrics': [{'name': 'accuracy-score', 'numberValue': float(accuracy_val), 'format': "PERCENTAGE"},
                               {'name': 'loss', 'numberValue': float(loss_val), 'format': "RAW"}]}
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f)
        print(f"evaluate_model: Metrics saved to {metrics_path}")

    except Exception as e:
        print(f"evaluate_model: Error: {e}")
        import traceback
        traceback.print_exc()
        error_metrics = {'metrics': [{'name': 'accuracy-score', 'numberValue': accuracy_val, 'format': "PERCENTAGE"},
                                     {'name': 'loss', 'numberValue': loss_val, 'format': "RAW"},
                                     {'name': 'evaluation-error', 'numberValue': 1, 'format': "RAW"}]}
        with open(metrics_path, 'w') as f:
            json.dump(error_metrics, f)
        raise e


@dsl.component(
    base_image=BASE_IMAGE,
    packages_to_install=['numpy', 'matplotlib']
)
def predict_on_sample(
    input_data_dir: dsl.InputPath('Dataset'),
    model_dir: dsl.InputPath('Model'),
    predictions_path: dsl.OutputPath('Predictions_Output')
):
    print("predict_on_sample: component script started.")
    import tensorflow as tf
    import numpy as np
    import os
    import json # Python's json

    print(f"predict_on_sample: TensorFlow version: {tf.__version__}")
    print(f"predict_on_sample: Keras version: {tf.keras.__version__}")

    print(f"predict_on_sample: Loading test data from {input_data_dir}")
    with np.load(os.path.join(input_data_dir, 'test.npz')) as data:
        x_test = data['x']
        y_test = data['y']

    print(f"predict_on_sample: Loading model from {model_dir} using TFSMLayer")
    loaded_layer = tf.keras.layers.TFSMLayer(model_dir, call_endpoint='serving_default')
    model = tf.keras.Sequential([loaded_layer])

    sample_image = x_test[0:1]
    sample_label = y_test[0]

    print(f"predict_on_sample: Predicting on sample image with shape: {sample_image.shape}")
    predictions_output = model.predict(sample_image, verbose=0)

    print(f"predict_on_sample: Raw predictions_output type: {type(predictions_output)}")

    if isinstance(predictions_output, dict):
        if 'dense_1' in predictions_output:
            prediction_probabilities_np = predictions_output['dense_1']
        elif 'output_0' in predictions_output:
            prediction_probabilities_np = predictions_output['output_0']
        elif len(predictions_output.keys()) == 1:
            prediction_probabilities_np = predictions_output[list(predictions_output.keys())[0]]
        else:
            raise ValueError(f"predict_on_sample: Cannot find output tensor in dict: {predictions_output.keys()}")
    else:
        prediction_probabilities_np = predictions_output
    
    prediction_probabilities_np = np.array(prediction_probabilities_np)
    predicted_class = np.argmax(prediction_probabilities_np[0])

    result = {
        "sample_index": 0,
        "true_label": int(sample_label),
        "predicted_label": int(predicted_class),
        "probabilities": prediction_probabilities_np[0].tolist()
    }

    print(f"predict_on_sample: Sample True Label: {sample_label}")
    print(f"predict_on_sample: Sample Predicted Label: {predicted_class}")
    
    with open(predictions_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"predict_on_sample: Prediction result saved to {predictions_path}")


# --- Pipeline Definition ---
@dsl.pipeline(
    name=PIPELINE_NAME,
    description=PIPELINE_DESCRIPTION
)
def mnist_compiled_pipeline_func( # Changed name to avoid conflict if script is imported
    epochs: int = 3,
    batch_size: int = 64
):
    preprocess_task = preprocess_data()
    preprocess_task.set_caching_options(True)
    preprocess_task.set_memory_request("1G").set_cpu_request("0.5")

    train_task = train_model(
        input_data_dir=preprocess_task.outputs['output_data_dir'],
        epochs=epochs,
        batch_size=batch_size
    )
    train_task.set_caching_options(True)
##    train_task.set_memory_request("2G").set_cpu_request("1")

    evaluate_task = evaluate_model(
        input_data_dir=preprocess_task.outputs['output_data_dir'],
        model_dir=train_task.outputs['model_dir']
    )
    evaluate_task.set_caching_options(True)
##    evaluate_task.set_memory_request("2G").set_cpu_request("1")

    predict_task = predict_on_sample(
        input_data_dir=preprocess_task.outputs['output_data_dir'],
        model_dir=train_task.outputs['model_dir']
    )
    predict_task.set_caching_options(True)
    predict_task.set_memory_request("1G").set_cpu_request("0.5")


# --- Main Execution: Compile the pipeline ---
if __name__ == '__main__':
    print(f"Starting KFP SDK version: {kfp.__version__}")
    print(f"Compiling pipeline: {PIPELINE_NAME}")
    print(f"Output YAML will be: {OUTPUT_YAML_FILENAME}")

    compiler.Compiler().compile(
        pipeline_func=mnist_compiled_pipeline_func, # Use the renamed function
        package_path=OUTPUT_YAML_FILENAME
    )

    print(f"Pipeline compiled successfully to {OUTPUT_YAML_FILENAME}")
    print("You can now upload this YAML file to the Kubeflow Pipelines UI.")
