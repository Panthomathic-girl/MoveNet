import os
import subprocess
from .config import load_config

def convert(model_ord, model_dir, check=True):
    cfg = load_config()
    checkpoints = cfg.get('checkpoints') or cfg.get('chk')
    if not checkpoints:
        raise RuntimeError('Converter config missing "checkpoints" entry in posenet/converter/config.yaml')
    if model_ord < 0 or model_ord >= len(checkpoints):
        raise ValueError('model_ord out of range')
    checkpoint_name = checkpoints[model_ord]
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, 'model-%s.pb' % checkpoint_name)
    if check and os.path.exists(model_path):
        return

    # Try to run tensorflowjs_converter CLI; if not available, raise with instructions.
    try:
        cmd = [
            'tensorflowjs_converter',
            '--input_format', 'tfjs_graph_model',
            '--output_format', 'tf_frozen_model',
            # adjust source path if your TFJS model is stored elsewhere
            os.path.join('tfjs_models', checkpoint_name),
            model_dir
        ]
        subprocess.check_call(cmd)
    except FileNotFoundError:
        raise RuntimeError(
            'tensorflowjs_converter not found. Install it with: pip install tensorflowjs\n'
            'Or convert the TFJS model manually and place the frozen .pb at: %s' % model_path
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError('Conversion failed: %s' % e)