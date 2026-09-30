"""Record the installed environment without training a model."""
import json, platform, subprocess, sys
from pathlib import Path
try:
    from importlib.metadata import version, PackageNotFoundError
except ImportError:
    try:
        from importlib_metadata import version, PackageNotFoundError
    except ImportError:
        from pkg_resources import get_distribution
        def version(name):return get_distribution(name).version
        PackageNotFoundError=Exception

record={'python':sys.version,'platform':platform.platform(),'packages':{}}
for name in ['torch','dgl','torch-scatter','numpy','scipy','scikit-learn','networkx','tqdm']:
    try:record['packages'][name]=version(name)
    except Exception:record['packages'][name]=None
try:
    import torch
    record['pytorch_cuda_build']=torch.version.cuda
    record['cuda_available']=torch.cuda.is_available()
    if record['cuda_available']:record['gpu']=torch.cuda.get_device_name(0)
except Exception as e:record['torch_import_error']=str(e)
out=Path('environment_actual.json')
out.write_text(json.dumps(record,indent=2),encoding='utf-8')
print(json.dumps(record,indent=2))
