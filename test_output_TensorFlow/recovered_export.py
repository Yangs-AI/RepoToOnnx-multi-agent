import os
import sys
from pathlib import Path

ROOT = Path(r'D:\ComputationalGraphExtractor\test_repos\segmentation_models-master')
OUTPUT = Path(r'D:\ComputationalGraphExtractor\test_output\scout_20261203_202235_402636\unet_vgg16.onnx')
os.environ['SM_FRAMEWORK'] = 'tf.keras'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_DETERMINISTIC_OPS'] = '1'
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np
import tensorflow as tf
import tf2onnx
import onnx
import segmentation_models as sm


def main():
    if Path(sm.__file__).resolve().parent != (ROOT / 'segmentation_models').resolve():
        raise RuntimeError('Imported segmentation_models from the wrong directory')
    tf.keras.backend.clear_session()
    tf.keras.backend.set_image_data_format('channels_last')
    tf.keras.backend.set_floatx('float32')
    tf.keras.utils.set_random_seed(20261203)
    tf.config.experimental.enable_op_determinism()
    model = sm.Unet(
        backbone_name='vgg16', input_shape=(None, None, 3),
        classes=1, activation='sigmoid', weights=None,
        encoder_weights=None, encoder_freeze=False,
        encoder_features='default', decoder_block_type='upsampling',
        decoder_filters=(256, 128, 64, 32, 16),
        decoder_use_batchnorm=True,
    )
    signature = [tf.TensorSpec([None, None, None, 3], tf.float32, name='image')]

    @tf.function(input_signature=signature)
    def forward(image):
        return tf.identity(model(image, training=False), name='segmentation')

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    graph, _ = tf2onnx.convert.from_function(
        forward, input_signature=signature, opset=18,
        output_path=str(OUTPUT),
    )
    onnx.checker.check_model(str(OUTPUT))
    if len(graph.graph.input) != 1 or len(graph.graph.output) != 1:
        raise RuntimeError('Expected exactly one ONNX input and one output')
    inp = graph.graph.input[0]
    out = graph.graph.output[0]
    for value in (inp, out):
        tensor = value.type.tensor_type
        if tensor.elem_type != onnx.TensorProto.FLOAT:
            raise RuntimeError('Expected float32 ONNX interface')
        if len(tensor.shape.dim) != 4:
            raise RuntimeError('Expected rank-four ONNX interface')
        if any(d.HasField('dim_value') for d in tensor.shape.dim[:3]):
            raise RuntimeError('Dynamic batch/spatial dimensions were not preserved')

    rng = np.random.default_rng(20261203)
    cases = []
    cases.append(np.zeros((1, 32, 32, 3), dtype=np.float32))
    cases.append(np.ones((1, 32, 32, 3), dtype=np.float32))
    cases.append(rng.uniform(0, 1, (2, 32, 64, 3)).astype(np.float32))
    cases.append(rng.uniform(-1, 1, (1, 64, 32, 3)).astype(np.float32))
    cases.append(rng.normal(0, 0.5, (1, 64, 64, 3)).astype(np.float32))

    yy, xx = np.meshgrid(np.linspace(0, 1, 64, dtype=np.float32),
                         np.linspace(0, 1, 96, dtype=np.float32), indexing='ij')
    cases.append(np.stack([xx, yy, (xx + yy) * 0.5], axis=-1)[None])
    yy_i, xx_i = np.indices((96, 64))
    board = ((yy_i + xx_i) % 2).astype(np.float32)
    cases.append(np.stack([board, 1 - board, board * 0.5], axis=-1)[None])
    impulse = np.zeros((1, 64, 64, 3), dtype=np.float32)
    impulse[0, 32, 32, 0] = 1
    impulse[0, 0, 0, 1] = 1
    impulse[0, -1, -1, 2] = 1
    cases.append(impulse)

    preprocess = sm.get_preprocessing('vgg16')
    rgb = rng.integers(0, 256, size=(1, 256, 256, 3)).astype(np.float32)
    cases.append(np.asarray(preprocess(rgb.copy()), dtype=np.float32))
    cases.append(np.asarray(preprocess(np.zeros((1, 32, 32, 3), dtype=np.float32)), dtype=np.float32))
    cases.append(np.asarray(preprocess(np.full((1, 32, 64, 3), 255, dtype=np.float32)), dtype=np.float32))
    bands = np.zeros((2, 64, 96, 3), dtype=np.float32)
    bands[0, :, :32, 0] = 255
    bands[0, :, 32:64, 1] = 255
    bands[0, :, 64:, 2] = 255
    bands[1] = 255 - bands[0]
    cases.append(np.asarray(preprocess(bands.copy()), dtype=np.float32))

    data = {}
    for i, x in enumerate(cases):
        x = np.ascontiguousarray(x, dtype=np.float32)
        if x.ndim != 4 or x.shape[-1] != 3 or any(d < 32 or d % 32 for d in x.shape[1:3]):
            raise RuntimeError('Invalid validation input shape')
        # Reference comes directly from the original framework and model instance.
        y = np.asarray(model(tf.convert_to_tensor(x), training=False).numpy(), dtype=np.float32)
        if y.shape != x.shape[:-1] + (1,):
            raise RuntimeError('Unexpected model output shape')
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise RuntimeError('Non-finite validation values')
        data[f'case{i}:input:{inp.name}'] = x
        data[f'case{i}:output:{out.name}'] = y
        print(f'case{i}: {x.shape} -> {y.shape}', flush=True)
    np.savez(str(OUTPUT.with_suffix('.validation.npz')), **data)
    print(f'Exported {OUTPUT}; saved {len(cases)} original-framework references', flush=True)


if __name__ == '__main__':
    main()
