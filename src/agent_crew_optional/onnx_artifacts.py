"""ONNX-format artifact discovery for the optional local embedding provider."""
from pathlib import Path


def external_weight_paths(model_path):
    """Include external tensors in nested graphs in the producer fingerprint."""
    import onnx

    model_path = Path(model_path)
    proto = onnx.load(str(model_path), load_external_data=False)
    return [
        model_path.parent / item.value
        for tensor in onnx.external_data_helper._get_all_tensors(proto)
        for item in tensor.external_data
        if item.key == "location"
    ]
